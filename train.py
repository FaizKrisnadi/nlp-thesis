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

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import (
    encode_texts,
    get_task_spec,
    load_split_data,
    validate_encode_options,
)


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy loss."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = model(**model_inputs)
        # Compute weighted cross-entropy in float32 to avoid fp16/bf16 dtype mismatches.
        logits = outputs.logits.float()
        weights = (
            self.class_weights.to(device=logits.device, dtype=logits.dtype)
            if self.class_weights is not None
            else None
        )
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute validation accuracy and macro F1 for model selection."""
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


class EncodedTextDataset(torch.utils.data.Dataset):
    """Dataset wrapping pre-tokenized encodings and integer labels."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int]):
        self.enc = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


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

    set_seed(args.seed)
    validate_encode_options(args.max_len, args.input_mode)

    label_names, _ = get_task_spec(args.task)
    num_labels = len(label_names)

    train_texts, train_labels, _ = load_split_data(args.train_file, args.task)
    val_texts, val_labels, _ = load_split_data(args.val_file, args.task)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_enc = encode_texts(
        tokenizer, train_texts, max_len=args.max_len, input_mode=args.input_mode
    )
    val_enc = encode_texts(
        tokenizer, val_texts, max_len=args.max_len, input_mode=args.input_mode
    )

    # Pad dynamically per batch, to the longest sequence in that batch.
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
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        logging_steps=20,
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=EncodedTextDataset(train_enc, train_labels),
        eval_dataset=EncodedTextDataset(val_enc, val_labels),
        data_collator=collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    main()
