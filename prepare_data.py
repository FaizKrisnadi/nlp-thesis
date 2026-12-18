"""Prepare stratified train/val/test splits for IndoBERT fine-tuning.

Inputs:
  --labels: thesis coded_outputs.csv with document_id, stance_code, frame_code.
            The reasoning column is deliberately dropped. Do not train on it:
            it was written to justify the label, so using it as input would leak
            the answer into the features.
  --texts: private CSV with document_id, full_text. This file is NOT in the
           public thesis repo, which was sanitized to remove full article text.
           Keep it private and do not publish it.

Outputs:
  train.csv, val.csv, test.csv with document_id, text, frame_label, stance_label
  split_stats.json with counts per split, per frame, and per stance.

Split: 70/15/15, seed 42, stratified by frame, because frame has the rarest
class (F3, 29 articles in the public coded outputs). Stance counts per split
are reported for checking, even though the split is not stratified by stance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from common import FRAME_MAP, STANCE_MAP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels, dtype=str)
    texts = pd.read_csv(args.texts, dtype=str)

    required_label_cols = {"document_id", "stance_code", "frame_code"}
    missing = required_label_cols - set(labels.columns)
    if missing:
        raise ValueError(f"Labels file is missing columns: {sorted(missing)}")
    if "document_id" not in texts.columns or "full_text" not in texts.columns:
        raise ValueError("Texts file must have document_id and full_text columns")

    # Drop the reasoning column explicitly, even if it is present. It must
    # never become a model input.
    labels = labels.drop(columns=["reasoning"], errors="ignore")

    merged = labels.merge(texts, on="document_id", how="inner", validate="one_to_one")
    if len(merged) == 0:
        raise ValueError("No document_id overlap between labels and texts. Check both files.")
    if len(merged) < len(labels):
        print(f"Warning: {len(labels) - len(merged)} labelled rows had no matching text and were dropped.")

    merged = merged.dropna(subset=["full_text"])
    merged = merged[merged["full_text"].str.strip() != ""]
    merged["frame_label"] = merged["frame_code"].map(FRAME_MAP)
    merged["stance_label"] = merged["stance_code"].map(STANCE_MAP)
    if merged["frame_label"].isna().any() or merged["stance_label"].isna().any():
        bad = merged[merged["frame_label"].isna() | merged["stance_label"].isna()]
        raise ValueError(f"Unknown frame or stance codes in rows: {bad['document_id'].tolist()[:10]}")
    merged["frame_label"] = merged["frame_label"].astype(int)
    merged["stance_label"] = merged["stance_label"].astype(int)

    data = merged[["document_id", "full_text", "frame_label", "stance_label"]].rename(
        columns={"full_text": "text"}
    )

    # 70/15/15 split, stratified by frame.
    train, temp = train_test_split(
        data, test_size=0.30, random_state=args.seed, stratify=data["frame_label"]
    )
    try:
        val, test = train_test_split(
            temp, test_size=0.50, random_state=args.seed, stratify=temp["frame_label"]
        )
    except ValueError:
        # Small classes can leave only 1 member in temp, which sklearn cannot
        # stratify. Fall back to a random val/test split and warn, rather
        # than failing. With the real 762-article data, F3 has about 9 articles
        # in temp, so the stratified path should be used there.
        print("Warning: stratified val/test split failed for a rare class, using random split.")
        val, test = train_test_split(temp, test_size=0.50, random_state=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    stats = {
        "seed": args.seed,
        "total": int(len(data)),
        "splits": {},
    }
    for name, split in [("train", train), ("val", val), ("test", test)]:
        stats["splits"][name] = {
            "n": int(len(split)),
            "frame_counts": {
                int(k): int(v)
                for k, v in split["frame_label"].value_counts().sort_index().items()
            },
            "stance_counts": {
                int(k): int(v)
                for k, v in split["stance_label"].value_counts().sort_index().items()
            },
        }
    with open(out_dir / "split_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Wrote {len(train)} train, {len(val)} val, {len(test)} test rows to {out_dir}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
