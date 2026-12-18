"""Shared constants, dataset loading, and tokenization helpers."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

FRAME_LABELS = ["F1", "F2", "F3", "F4", "F5"]
STANCE_LABELS = ["Supportive", "Neutral", "Opposed"]

FRAME_MAP = {label: idx for idx, label in enumerate(FRAME_LABELS)}
STANCE_MAP = {label: idx for idx, label in enumerate(STANCE_LABELS)}

TASK_LABELS = {
    "frame": FRAME_LABELS,
    "stance": STANCE_LABELS,
}


def get_task_spec(task: str) -> tuple[list[str], str]:
    """Return (label_names, label_column) for a supported classification task."""
    if task not in TASK_LABELS:
        raise ValueError(f"Unsupported task: {task!r}. Expected one of {sorted(TASK_LABELS)}")
    label_col = "frame_label" if task == "frame" else "stance_label"
    return TASK_LABELS[task], label_col


def validate_encode_options(max_len: int, input_mode: str) -> None:
    """Validate sequence length and truncation mode before encoding."""
    if input_mode not in {"head", "head_tail"}:
        raise ValueError(f"Unsupported input_mode: {input_mode!r}")
    if max_len < 4:
        raise ValueError(f"max_len must be >= 4, got {max_len}")


def encode_texts(
    tokenizer: Any,
    texts: list[str],
    max_len: int = 512,
    input_mode: str = "head",
    pad: bool = False,
    return_tensors: str | None = None,
) -> Any:
    """Tokenize texts using head or head+tail truncation with special tokens."""
    validate_encode_options(max_len, input_mode)
    if input_mode == "head":
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=pad,
            return_tensors=return_tensors,
        )

    num_special = len(tokenizer.build_inputs_with_special_tokens([]))
    budget = max_len - num_special
    if budget < 2:
        raise ValueError(
            f"max_len={max_len} leaves only {budget} content tokens after "
            f"{num_special} special tokens"
        )

    # Split the content budget so both head and tail keep at least 1 token.
    tail_len = budget // 2
    head_len = budget - tail_len
    raw = tokenizer(texts, add_special_tokens=False)["input_ids"]
    input_ids = []
    attention_mask = []
    for ids in raw:
        if len(ids) > budget:
            ids = ids[:head_len] + ids[-tail_len:]
        seq = tokenizer.build_inputs_with_special_tokens(ids)
        input_ids.append(seq)
        attention_mask.append([1] * len(seq))

    encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
    if pad or return_tensors is not None:
        return tokenizer.pad(encoded, padding=pad, return_tensors=return_tensors)
    return encoded


def _parse_int_label(raw_value: Any, label_col: str, path: str | Path, row_idx: int) -> int:
    """Parse an integer class label strictly without float truncation."""
    if isinstance(raw_value, bool):
        raise ValueError(f"Invalid boolean label in {label_col!r} of {path} at row {row_idx}")
    text_val = str(raw_value).strip()
    if not text_val:
        raise ValueError(f"Missing label in {label_col!r} of {path} at row {row_idx}")
    try:
        return int(text_val)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer label {raw_value!r} in {label_col!r} of {path} at row {row_idx}"
        ) from exc


def load_split_data(
    path: str | Path,
    task: str,
    require_document_id: bool = False,
) -> tuple[list[str], list[int], list[str] | None]:
    """Load and validate split CSV rows without coercing missing values to 'nan'."""
    label_names, label_col = get_task_spec(task)
    csv.field_size_limit(min(sys.maxsize, 10 * 1024 * 1024))

    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file is empty or missing header: {csv_path}")

        required = ["text", label_col]
        if require_document_id:
            required.append("document_id")
        missing_cols = [col for col in required if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns in {csv_path}: {missing_cols}")

        texts: list[str] = []
        labels: list[int] = []
        doc_ids: list[str] = []
        valid_labels = set(range(len(label_names)))

        for row_idx, row in enumerate(reader):
            raw_text = row.get("text")
            if raw_text is None or raw_text.strip() == "":
                raise ValueError(f"Missing or empty 'text' in {csv_path} at row {row_idx}")

            if require_document_id:
                raw_doc_id = row.get("document_id")
                if raw_doc_id is None or raw_doc_id.strip() == "":
                    raise ValueError(
                        f"Missing or empty 'document_id' in {csv_path} at row {row_idx}"
                    )
                doc_ids.append(raw_doc_id)

            label = _parse_int_label(row.get(label_col), label_col, csv_path, row_idx)
            if label not in valid_labels:
                raise ValueError(
                    f"Out-of-range label {label} in {label_col!r} of {csv_path} at row {row_idx}"
                )

            texts.append(raw_text)
            labels.append(label)

    if not texts:
        raise ValueError(f"Dataset contains no rows: {csv_path}")

    return texts, labels, (doc_ids if require_document_id else None)
