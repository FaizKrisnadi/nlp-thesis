"""Fine-tune a multilingual BERT for one thesis task at a time: frame or stance.

Model: bert-base-multilingual-cased by default.
Correction 2026-11-06: the original default was indobenchmark/indobert-base-p1.
Faiz confirmed 2026-11-06 that the corpus is mixed: English 555 (70.7%),
Bahasa Indonesia 230 (29.3%), of 785 clean corpus rows. IndoBERT,
pretrained on Indonesian only, is the wrong main model for a
majority-English bilingual corpus, and English BERT would be wrong for
the Indonesian third. The main model is therefore multilingual BERT,
trained on the bilingual labelled articles (753 of 762), see README.md.
An English-only version was prepared as an ablation in data/splits_en/,
but it is not the main run.
Starting hyperparameters: lr 2e-5, batch size 16, 4 epochs, AdamW,
max length 512 tokens. Tune on validation data, not on test data.

Class imbalance: F3 has only 29 articles in the thesis labels, so a plain
cross-entropy loss would underweight it. This script computes class weights
from the training split and uses them in a weighted loss. That helps, but it
does not make F3 easy. Report per-class scores.

Note on truncation: news articles are longer than 512 tokens. This first
version truncates to the first 512 tokens. Record that as a limitation.
A later experiment can test title plus lead, or a sliding window, and check
whether F5 vs F1 confusion changes.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

FRAME_LABELS = ["F1", "F2", "F3", "F4", "F5"]
STANCE_LABELS = ["Supportive", "Neutral", "Opposed"]


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy loss."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def load_data(path, task):
    df = pd.read_csv(path)
    label_col = "frame_label" if task == "frame" else "stance_label"
    return df["text"].astype(str).tolist(), df[label_col].astype(int).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["frame", "stance"], required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--val_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="bert-base-multilingual-cased")
    parser.add_argument("--epochs", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--input_mode", choices=["head", "head_tail"], default="head")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    label_names = FRAME_LABELS if args.task == "frame" else STANCE_LABELS
    num_labels = len(label_names)

    train_texts, train_labels = load_data(args.train_file, args.task)
    val_texts, val_labels = load_data(args.val_file, args.task)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(texts):
        if args.input_mode == "head":
            return tokenizer(
                texts, truncation=True, max_length=args.max_len, padding=False
            )
        # head_tail: first half of the token budget from the start of the
        # article, second half from the end, so the conclusion is not lost
        # when an article exceeds max_len. Same budget as head mode.
        half = (args.max_len - 2) // 2
        raw = tokenizer(texts, add_special_tokens=False)["input_ids"]
        input_ids = []
        attention_mask = []
        for ids in raw:
            if len(ids) > args.max_len - 2:
                ids = ids[:half] + ids[-half:]
            seq = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
            input_ids.append(seq)
            attention_mask.append([1] * len(seq))
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    train_enc = tokenize(train_texts)
    val_enc = tokenize(val_texts)

    class TorchDataset(torch.utils.data.Dataset):
        def __init__(self, enc, labels):
            self.enc = enc
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    # Pad dynamically per batch, to the longest sequence in that batch.
    from transformers import DataCollatorWithPadding

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=num_labels
    )

    classes = np.unique(train_labels)
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=np.array(train_labels)
    )
    # Align weights to the full 0..num_labels-1 range, in case a class is
    # absent from a small training split.
    full_weights = np.ones(num_labels, dtype=np.float32)
    for cls, w in zip(classes, weights):
        full_weights[int(cls)] = w
    class_weights = torch.tensor(full_weights, dtype=torch.float32)
    print(f"Class weights for {args.task}: {full_weights.tolist()}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=args.seed,
        logging_steps=20,
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=TorchDataset(train_enc, train_labels),
        eval_dataset=TorchDataset(val_enc, val_labels),
        data_collator=collator,
        class_weights=class_weights,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
