"""Regenerate the README figures from the verified metrics in outputs/.

Run from the repo root:  python3 figures/make_figures.py

Outputs (SVG, so they stay text and version well):
  figures/results-overview.svg   grouped accuracy / macro F1 bars, frame and stance
  figures/xlmr-frame-confusion.svg   XLM-R large frame confusion matrix, mean of 5 seeds

All numbers come from the TF-IDF metrics.json files and the five-seed run files
in outputs/colab-grid/, never from hand-typed values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
sys.path.insert(0, str(ROOT))

from summarize_grid import LABELS, confusion, load_predictions, selected_settings  # noqa: E402

MODELS = [
    ("TF-IDF", None),
    ("XLM-R\nbase", "XLM-R base"),
    ("mBERT", "mBERT"),
    ("mDeBERTa\nbase", "mDeBERTa-v3 base"),
    ("XLM-R\nlarge", "XLM-R large"),
]

ACCENT = "#2f5d7c"   # accuracy bars, dark slate blue
LIGHT = "#7fb3b0"    # macro F1 bars, muted teal
HEAT = "Blues"


def load_scores(task):
    """Accuracy and macro F1 per model, as (mean, standard deviation) over seeds."""
    chosen = selected_settings()
    out = {"accuracy": [], "macro_f1": []}
    for _, model in MODELS:
        if model is None:
            path = ROOT / f"outputs/tfidf-baseline/tfidf_{task}_metrics.json"
            m = json.loads(path.read_text(encoding="utf-8"))
            for k in out:
                out[k].append((m[k], 0.0))
        else:
            for k in out:
                v = [float(r[f"test_{k}"]) for r in chosen[(task, model)]]
                out[k].append((np.mean(v), np.std(v, ddof=1)))
    return out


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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(MODELS))
    width = 0.38
    for ax, task, title in [
        (axes[0], "frame", "Frame (5 classes)"),
        (axes[1], "stance", "Stance (3 classes)"),
    ]:
        scores = load_scores(task)
        for offset, key, color in (
            (-width / 2, "accuracy", ACCENT),
            (width / 2, "macro_f1", LIGHT),
        ):
            means = [m for m, _ in scores[key]]
            sds = [s for _, s in scores[key]]
            ax.bar(x + offset, means, width, color=color)
            for xi, mean, sd in zip(x + offset, means, sds):
                if sd:
                    ax.errorbar(xi, mean, yerr=sd, color="#555555", linewidth=1, capsize=2.5)
                ax.text(
                    xi,
                    mean + sd + 0.008,
                    f"{mean:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#333333",
                )
        ax.set_title(title, fontsize=11, color="#222222", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in MODELS], fontsize=10)
        ax.set_ylim(0.50, 0.88)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8])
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
    labels = LABELS["frame"]
    _, true, preds = load_predictions("frame", "XLM-R large")
    counts = np.mean([confusion(true, p, len(labels)) for p in preds], axis=0)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(counts, cmap=HEAT, vmin=0, vmax=counts.max())
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11, color="#444444")
    ax.set_ylabel("True", fontsize=11, color="#444444")
    ax.set_title("XLM-R large frame, test set (n=113), mean of 5 seeds", fontsize=12, color="#222222", pad=12)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            color = "white" if counts[i, j] > counts.max() * 0.55 else "#222222"
            ax.text(j, i, f"{counts[i, j]:.1f}", ha="center", va="center", fontsize=12, color=color)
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
