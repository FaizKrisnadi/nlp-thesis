"""TF-IDF plus logistic regression baseline, on the same splits as IndoBERT.

This is the classical baseline from the CS NLP ladder, step 1. It uses the
full article text, unlike the IndoBERT starter which truncates to 512 tokens,
so it is not a perfectly matched comparison, but it gives a real number to
beat and a sanity check that the splits and labels are learnable at all.

Reports accuracy, macro F1, weighted F1, per-class scores, and a confusion
matrix, for frame and for stance separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from common import get_task_spec, load_split_data


def run(task, splits_dir, out_dir):
    label_names, _ = get_task_spec(task)
    train_texts, y_train, _ = load_split_data(Path(splits_dir) / "train.csv", task)
    test_texts, y_test, _ = load_split_data(Path(splits_dir) / "test.csv", task)

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    x_train = vec.fit_transform(train_texts)
    x_test = vec.transform(test_texts)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    label_indices = list(range(len(label_names)))
    metrics = {
        "task": task,
        "model": "tfidf-logreg",
        "n_train": int(len(train_texts)),
        "n_test": int(len(test_texts)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "per_class": classification_report(
            y_test,
            y_pred,
            labels=label_indices,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"tfidf_{task}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    cm = confusion_matrix(y_test, y_pred, labels=label_indices)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(out / f"tfidf_{task}_confusion_matrix.csv")
    print(f"--- {task} ---")
    print(json.dumps({k: metrics[k] for k in ["accuracy", "macro_f1", "weighted_f1"]}, indent=2))
    print(cm_df)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", default="data/splits")
    parser.add_argument("--out_dir", default="outputs/tfidf-baseline")
    args = parser.parse_args()
    run("frame", args.splits_dir, args.out_dir)
    run("stance", args.splits_dir, args.out_dir)


if __name__ == "__main__":
    main()
