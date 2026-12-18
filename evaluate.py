"""Evaluate a fine-tuned IndoBERT model on the held-out test split.

Reports accuracy, macro F1, weighted F1, per-class precision, recall, and
F1, and writes a confusion matrix CSV. The test labels here are thesis
labels, so the scores measure fidelity to the thesis labeller, not accuracy
against independent human gold labels. Keep that wording in any write-up.

Do not compare these scores directly with thesis inter-model agreement
(72% stance, 81% frame for ChatGPT vs Claude). Agreement between two models
is not the same metric as accuracy against a held-out label set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (
    encode_texts,
    get_task_spec,
    load_split_data,
    validate_encode_options,
)


def select_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU for evaluation."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["frame", "stance"], required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--input_mode", choices=["head", "head_tail"], default="head")
    args = parser.parse_args()

    validate_encode_options(args.max_len, args.input_mode)
    label_names, _ = get_task_spec(args.task)
    texts, y_true, doc_ids = load_split_data(
        args.test_file, args.task, require_document_id=True
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    device = select_device()
    model.to(device)

    y_pred = []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i : i + args.batch_size]
            enc = encode_texts(
                tokenizer,
                batch,
                max_len=args.max_len,
                input_mode=args.input_mode,
                pad=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            y_pred.extend(torch.argmax(logits, dim=-1).cpu().tolist())

    label_indices = list(range(len(label_names)))
    metrics = {
        "task": args.task,
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    metrics["per_class"] = report

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    pred_df = pd.DataFrame(
        {
            "document_id": doc_ids,
            "true_label": [label_names[i] for i in y_true],
            "pred_label": [label_names[i] for i in y_pred],
        }
    )
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(cm_df)


if __name__ == "__main__":
    main()
