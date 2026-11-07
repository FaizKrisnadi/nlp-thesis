"""TF-IDF plus logistic regression baseline, on the same splits as IndoBERT.

This is the classical baseline from the CS NLP ladder, step 1. It uses the
full article text, unlike the IndoBERT starter which truncates to 512 tokens,
so it is not a perfectly matched comparison, but it gives a real number to
beat and a sanity check that the splits and labels are learnable at all.

Reports accuracy, macro F1, weighted F1, per-class scores, and a confusion
matrix, for frame and for stance separately.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

FRAME_LABELS = ["F1", "F2", "F3", "F4", "F5"]
STANCE_LABELS = ["Supportive", "Neutral", "Opposed"]


def run(task, splits_dir, out_dir):
    label_names = FRAME_LABELS if task == "frame" else STANCE_LABELS
    label_col = "frame_label" if task == "frame" else "stance_label"
    train = pd.read_csv(Path(splits_dir) / "train.csv")
    test = pd.read_csv(Path(splits_dir) / "test.csv")

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    x_train = vec.fit_transform(train["text"].astype(str))
    x_test = vec.transform(test["text"].astype(str))
    y_train = train[label_col].astype(int)
    y_test = test[label_col].astype(int)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    metrics = {
        "task": task,
        "model": "tfidf-logreg",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "per_class": classification_report(
            y_test, y_pred, target_names=label_names, output_dict=True, zero_division=0
        ),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"tfidf_{task}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(label_names))))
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
