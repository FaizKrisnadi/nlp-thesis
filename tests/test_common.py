"""Unit tests for shared constants, CSV validation, and tokenization helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from common import (
    FRAME_LABELS,
    FRAME_MAP,
    STANCE_LABELS,
    STANCE_MAP,
    encode_texts,
    get_task_spec,
    load_split_data,
)


class FakeTokenizer:
    """Minimal tokenizer implementing build_inputs_with_special_tokens without cls/sep attrs."""

    def __init__(self, bos_id: int = 101, eos_id: int = 102, pad_id: int = 0, extra_special: int = 0):
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.extra_special = extra_special

    def build_inputs_with_special_tokens(self, token_ids_0: list[int]) -> list[int]:
        prefix = [self.bos_id] + [999] * self.extra_special
        return prefix + list(token_ids_0) + [self.eos_id]

    def __call__(
        self,
        texts: list[str],
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, list[list[int]]]:
        all_ids: list[list[int]] = []
        all_masks: list[list[int]] = []
        for text in texts:
            ids = [int(tok) for tok in text.split()]
            if add_special_tokens:
                if truncation and max_length is not None:
                    num_special = len(self.build_inputs_with_special_tokens([]))
                    ids = ids[: max(0, max_length - num_special)]
                ids = self.build_inputs_with_special_tokens(ids)
            all_ids.append(ids)
            all_masks.append([1] * len(ids))

        encoded = {"input_ids": all_ids, "attention_mask": all_masks}
        if padding or return_tensors is not None:
            return self.pad(encoded, padding=padding, return_tensors=return_tensors)
        return encoded

    def pad(
        self,
        encoded: dict[str, list[list[int]]],
        padding: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, list[list[int]]]:
        seqs = encoded["input_ids"]
        masks = encoded.get("attention_mask")
        max_len = max((len(s) for s in seqs), default=0) if padding else 0
        padded_ids = []
        padded_masks = []
        for idx, seq in enumerate(seqs):
            pad_n = max(0, max_len - len(seq))
            padded_ids.append(seq + [self.pad_id] * pad_n)
            base_mask = masks[idx] if masks is not None else [1] * len(seq)
            padded_masks.append(base_mask + [0] * pad_n)
        return {"input_ids": padded_ids, "attention_mask": padded_masks}


class TestCommon(unittest.TestCase):
    def test_task_spec_and_label_maps(self) -> None:
        self.assertEqual(FRAME_MAP, {"F1": 0, "F2": 1, "F3": 2, "F4": 3, "F5": 4})
        self.assertEqual(STANCE_MAP, {"Supportive": 0, "Neutral": 1, "Opposed": 2})
        self.assertEqual(get_task_spec("frame"), (FRAME_LABELS, "frame_label"))
        self.assertEqual(get_task_spec("stance"), (STANCE_LABELS, "stance_label"))
        with self.assertRaises(ValueError):
            get_task_spec("unknown")

    def test_encode_texts_head_and_head_tail_parity(self) -> None:
        tok = FakeTokenizer()
        texts = ["10 11 12 13 14 15 16 17", "20 21"]

        train_ht = encode_texts(tok, texts, max_len=6, input_mode="head_tail")
        eval_ht = encode_texts(tok, texts, max_len=6, input_mode="head_tail", pad=True, return_tensors="pt")

        # Budget is 6 - 2 = 4 => first 2 + last 2 tokens wrapped by [101, ..., 102].
        self.assertEqual(train_ht["input_ids"][0], [101, 10, 11, 16, 17, 102])
        self.assertEqual(train_ht["input_ids"][1], [101, 20, 21, 102])
        self.assertEqual(eval_ht["input_ids"][0], train_ht["input_ids"][0])
        self.assertEqual(eval_ht["input_ids"][1], [101, 20, 21, 102, 0, 0])
        self.assertEqual(eval_ht["attention_mask"][1], [1, 1, 1, 1, 0, 0])

        train_head = encode_texts(tok, texts, max_len=6, input_mode="head")
        self.assertEqual(train_head["input_ids"][0], [101, 10, 11, 12, 13, 102])

    def test_encode_texts_validates_max_len_and_mode(self) -> None:
        tok = FakeTokenizer()
        for bad_len in (-1, 0, 2, 3):
            with self.assertRaises(ValueError):
                encode_texts(tok, ["1 2 3 4 5"], max_len=bad_len, input_mode="head_tail")

        # max_len=4 is the minimum valid length for a 2-special-token tokenizer.
        res = encode_texts(tok, ["1 2 3 4 5"], max_len=4, input_mode="head_tail")
        self.assertEqual(res["input_ids"][0], [101, 1, 5, 102])

        # 3 special tokens with max_len=4 leaves budget=1 (<2) and must fail cleanly.
        three_special = FakeTokenizer(extra_special=1)
        with self.assertRaises(ValueError):
            encode_texts(three_special, ["1 2 3 4"], max_len=4, input_mode="head_tail")

        with self.assertRaises(ValueError):
            encode_texts(tok, ["1 2"], max_len=8, input_mode="sliding")

    def test_load_split_data_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            valid = tmp_dir / "valid.csv"
            valid.write_text(
                "document_id,text,frame_label,stance_label\n"
                "doc1,Hello world,0,1\n"
                "doc2,NA,4,2\n",
                encoding="utf-8",
            )
            texts, labels, doc_ids = load_split_data(valid, "frame", require_document_id=True)
            self.assertEqual(texts, ["Hello world", "NA"])
            self.assertEqual(labels, [0, 4])
            self.assertEqual(doc_ids, ["doc1", "doc2"])

            missing_doc = tmp_dir / "no_doc_id.csv"
            missing_doc.write_text("text,frame_label\nHello,0\n", encoding="utf-8")
            # Optional for training, required for evaluation.
            t_only, l_only, d_none = load_split_data(missing_doc, "frame", require_document_id=False)
            self.assertEqual((t_only, l_only, d_none), (["Hello"], [0], None))
            with self.assertRaises(ValueError):
                load_split_data(missing_doc, "frame", require_document_id=True)

            empty_text = tmp_dir / "empty_text.csv"
            empty_text.write_text("document_id,text,frame_label\ndoc1,,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_split_data(empty_text, "frame")

            bad_label = tmp_dir / "bad_label.csv"
            bad_label.write_text("document_id,text,frame_label\ndoc1,Hello,9\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_split_data(bad_label, "frame")


if __name__ == "__main__":
    unittest.main()
