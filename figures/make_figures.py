"""Regenerate the README figures from the verified metrics in outputs/.

Run from the repo root:  python3 figures/make_figures.py

Outputs (SVG, so they stay text and version well):
  figures/results-overview.svg   grouped accuracy / macro F1 bars, frame and stance
  figures/xlmr-frame-confusion.svg   XLM-R frame confusion matrix, test set

All numbers come from the metrics.json and confusion_matrix.csv files in
outputs/, never from hand-typed values.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

MODELS = [
    ("TF-IDF", "tfidf"),
    ("mBERT\nhead", "mbert"),
    ("mBERT\nhead+tail", "mbert-headtail"),
    ("XLM-R", "xlmr"),
]

PATHS = {
    ("frame", "tfidf"): "outputs/tfidf-baseline/tfidf_frame_metrics.json",
    ("frame", "mbert"): "outputs/mbert-frame/eval/metrics.json",
    ("frame", "mbert-headtail"): "outputs/mbert-headtail-frame/eval/metrics.json",
    ("frame", "xlmr"): "outputs/xlmr-frame-C/eval/metrics.json",
    ("stance", "tfidf"): "outputs/tfidf-baseline/tfidf_stance_metrics.json",
    ("stance", "mbert"): "outputs/mbert-stance/eval/metrics.json",
    ("stance", "mbert-headtail"): "outputs/mbert-headtail-stance/eval/metrics.json",
    ("stance", "xlmr"): "outputs/xlmr-stance-B/eval/metrics.json",
}

ACCENT = "#2f5d7c"   # accuracy bars, dark slate blue
LIGHT = "#7fb3b0"    # macro F1 bars, muted teal
HEAT = "Blues"


def load_metrics(task, key):
    with open(ROOT / PATHS[(task, key)], encoding="utf-8") as f:
        m = json.load(f)
    return m["accuracy"], m["macro_f1"]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=10)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def results_overview(png_dir: Path | None = None) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    x = np.arange(len(MODELS))
    width = 0.38
    for ax, task, title in [
        (axes[0], "frame", "Frame (5 classes)"),
        (axes[1], "stance", "Stance (3 classes)"),
    ]:
        acc = [load_metrics(task, key)[0] for _, key in MODELS]
        f1 = [load_metrics(task, key)[1] for _, key in MODELS]
        b1 = ax.bar(x - width / 2, acc, width, label="Accuracy", color=ACCENT)
        b2 = ax.bar(x + width / 2, f1, width, label="Macro F1", color=LIGHT)
        for bars in (b1, b2):
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.008,
                    f"{bar.get_height():.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#333333",
                )
        ax.set_title(title, fontsize=11, color="#222222", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in MODELS], fontsize=10)
        ax.set_ylim(0.55, 0.78)
        ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75])
        ax.set_ylabel("Score", fontsize=10, color="#444444")
        style(ax)
    fig.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=ACCENT),
            plt.Rectangle((0, 0), 1, 1, color=LIGHT),
        ],
        labels=["Accuracy", "Macro F1"],
        frameon=False,
        fontsize=10,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    out_svg = FIG_DIR / "results-overview.svg"
    fig.savefig(out_svg, format="svg")
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / "results-overview.png", format="png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out_svg}")


def xlmr_frame_confusion(png_dir: Path | None = None) -> None:
    path = ROOT / "outputs/xlmr-frame-C/eval/confusion_matrix.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    labels = rows[0][1:]
    counts = np.array([[int(v) for v in row[1:]] for row in rows[1:]], dtype=float)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(counts, cmap=HEAT, vmin=0, vmax=counts.max())
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11, color="#444444")
    ax.set_ylabel("True", fontsize=11, color="#444444")
    ax.set_title("XLM-R frame, test set (n=113)", fontsize=12, color="#222222", pad=12)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            value = int(counts[i, j])
            color = "white" if counts[i, j] > counts.max() * 0.55 else "#222222"
            ax.text(j, i, str(value), ha="center", va="center", fontsize=12, color=color)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    out_svg = FIG_DIR / "xlmr-frame-confusion.svg"
    fig.savefig(out_svg, format="svg")
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / "xlmr-frame-confusion.png", format="png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out_svg}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--png-dir",
        type=Path,
        default=None,
        help="Optional directory to write PNG copies alongside the SVG figures.",
    )
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results_overview(png_dir=args.png_dir)
    xlmr_frame_confusion(png_dir=args.png_dir)


if __name__ == "__main__":
    main()
