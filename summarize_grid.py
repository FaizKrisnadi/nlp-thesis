"""Recompute the five-seed results in the README from the published run files.

Run from the repo root:  python3 summarize_grid.py

Reads outputs/colab-grid/runs.csv (one row per training run) and
outputs/colab-grid/selected_test_predictions.csv (test predictions for the
setting each model was given by mean validation macro F1). Intervals come from
resampling the 113 test articles 2,000 times, averaging over the five seeds.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = ROOT / "outputs/colab-grid"
LABELS = {
    "frame": ["F1", "F2", "F3", "F4", "F5"],
    "stance": ["Supportive", "Neutral", "Opposed"],
}
MODELS = ["XLM-R base", "mBERT", "mDeBERTa-v3 base", "XLM-R large"]
# Grids in which settings were chosen. The others are the input-length comparison.
SELECTION_GRIDS = {"colab-grid", "colab-grid-mbert", "colab-grid-mdeb"}


def read(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def confusion(true: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(true * k + pred, minlength=k * k).reshape(k, k)


def macro_f1(cm: np.ndarray) -> np.ndarray:
    """Macro F1 from confusion matrices (last two axes: true, predicted)."""
    per = class_f1(cm)
    return np.nanmean(per, axis=-1)


def class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.einsum("...ii->...i", cm)
    total = cm.sum(-1) + cm.sum(-2)
    return np.where(total > 0, 2 * tp / np.maximum(total, 1), np.nan)


def resampled(true: np.ndarray, pred: np.ndarray, k: int, weights: np.ndarray):
    onehot = np.zeros((len(true), k * k), dtype=np.int64)
    onehot[np.arange(len(true)), true * k + pred] = 1
    cms = (weights @ onehot).reshape(-1, k, k)
    return macro_f1(cms), np.einsum("bii->b", cms) / len(true)


def selected_settings() -> dict[tuple[str, str], list[dict[str, str]]]:
    """For each task and model, the setting with the best mean validation macro F1."""
    groups = defaultdict(list)
    for r in read(GRID / "runs.csv"):
        if r["grid"] in SELECTION_GRIDS:
            groups[(r["task"], r["model"], r["lr"], r["epochs"])].append(r)
    best = {}
    for key, rows in groups.items():
        score = np.mean([float(r["val_macro_f1"]) for r in rows])
        if key[:2] not in best or score > best[key[:2]][0]:
            best[key[:2]] = (score, rows)
    return {k: rows for k, (_, rows) in best.items()}


def load_predictions(task: str, model: str):
    """Return document ids, true labels, and one prediction array per seed."""
    code = {label: i for i, label in enumerate(LABELS[task])}
    seeds = defaultdict(dict)
    truth = {}
    for r in read(GRID / "selected_test_predictions.csv"):
        if r["task"] == task and r["model"] == model:
            seeds[r["seed"]][r["document_id"]] = code[r["pred_label"]]
            truth[r["document_id"]] = code[r["true_label"]]
    ids = list(truth)
    true = np.array([truth[i] for i in ids])
    return ids, true, [np.array([p[i] for i in ids]) for p in seeds.values()]


def fmt(values) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def main() -> None:
    runs = read(GRID / "runs.csv")
    print(f"{len(runs)} runs; " + ", ".join(
        f"{g} {sum(r['gpu'] == g for r in runs)}" for g in ("L4", "T4")))
    lang = {r["document_id"]: r["langdetect_lang"] for r in read(ROOT / "data/language.csv")}
    chosen = selected_settings()
    for task, labels in LABELS.items():
        k = len(labels)
        code = {label: i for i, label in enumerate(labels)}
        tfidf = {
            r["document_id"]: code[r["pred_label"]]
            for r in read(ROOT / f"outputs/error-analysis/tfidf_{task}_predictions.csv")
        }
        for model in MODELS:
            rows = chosen[(task, model)]
            ids, true, preds = load_predictions(task, model)
            cms = [confusion(true, p, k) for p in preds]
            print(f"\n{task} | {model} | lr {rows[0]['lr']}, {rows[0]['epochs']} epochs")
            print("  macro F1", fmt([macro_f1(c) for c in cms]),
                  " accuracy", fmt([np.trace(c) / c.sum() for c in cms]))
            # The predictions must agree with the scores logged at training time.
            logged = sorted(float(r["test_macro_f1"]) for r in rows)
            assert np.allclose(sorted(macro_f1(c) for c in cms), logged, atol=1e-5)
            per = np.array([class_f1(c) for c in cms])
            print("  per class", "; ".join(
                f"{label} {fmt(per[:, i])}" for i, label in enumerate(labels)))
            for code_, name in (("en", "English"), ("id", "Indonesian")):
                idx = np.array([i for i, d in enumerate(ids) if lang[d] == code_])
                print(f"  {name} n={len(idx)} macro F1",
                      fmt([macro_f1(confusion(true[idx], p[idx], k)) for p in preds]))
            base = np.array([tfidf[d] for d in ids])
            rng = np.random.default_rng(0)
            n = len(true)
            w = rng.multinomial(n, np.full(n, 1 / n), 2000)
            bf, ba = resampled(true, base, k, w)
            scores = [resampled(true, p, k, w) for p in preds]
            for name, diff in (
                ("macro F1", np.mean([s[0] for s in scores], axis=0) - bf),
                ("accuracy", np.mean([s[1] for s in scores], axis=0) - ba),
            ):
                lo, hi = np.percentile(diff, [2.5, 97.5])
                print(f"  minus TF-IDF, {name}: 95% interval {lo:+.3f} to {hi:+.3f}")

    print("\nXLM-R large, start only against start plus end, batch 16 by accumulation")
    for task in LABELS:
        for grid in ("colab-grid-h16", "colab-grid-ht16"):
            print(" ", task, grid, fmt(
                [float(r["test_macro_f1"]) for r in runs if r["grid"] == grid and r["task"] == task]))


if __name__ == "__main__":
    main()
