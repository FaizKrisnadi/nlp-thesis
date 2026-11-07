"""Evaluate a fine-tuned IndoBERT model on the held-out test split.

Reports accuracy, macro F1, weighted F1, per-class precision, recall, and
F1, and writes a confusion matrix CSV. The test labels here are thesis
labels, so the scores measure fidelity to the thesis labeller, not accuracy
against independent human gold labels. Keep that wording in any write-up.

Do not compare these scores directly with thesis inter-model agreement
(72% stance, 81% frame for ChatGPT vs Claude). Agreement between two models
is not the same metric as accuracy against a held-out label set.
"""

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

FRAME_LABELS = ["F1", "F2", "F3", "F4", "F5"]
STANCE_LABELS = ["Supportive", "Neutral", "Opposed"]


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

    label_names = FRAME_LABELS if args.task == "frame" else STANCE_LABELS
    label_col = "frame_label" if args.task == "frame" else "stance_label"

    df = pd.read_csv(args.test_file)
    texts = df["text"].astype(str).tolist()
    y_true = df[label_col].astype(int).tolist()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def encode(batch):
        if args.input_mode == "head":
            return tokenizer(
                batch, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt"
            )
        # head_tail: same rule as train.py, first half from the start,
        # second half from the end of the article.
        half = (args.max_len - 2) // 2
        raw = tokenizer(batch, add_special_tokens=False)["input_ids"]
        seqs = []
        for ids in raw:
            if len(ids) > args.max_len - 2:
                ids = ids[:half] + ids[-half:]
            seqs.append([tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id])
        return tokenizer.pad(
            {"input_ids": seqs}, padding=True, return_tensors="pt"
        )

    y_pred = []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i : i + args.batch_size]
            enc = encode(batch).to(device)
            logits = model(**enc).logits
            y_pred.extend(torch.argmax(logits, dim=-1).cpu().tolist())

    metrics = {
        "task": args.task,
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0
    )
    metrics["per_class"] = report

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    pred_df = df[["document_id"]].copy()
    pred_df["true_label"] = [label_names[i] for i in y_true]
    pred_df["pred_label"] = [label_names[i] for i in y_pred]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(cm_df)


if __name__ == "__main__":
    main()
