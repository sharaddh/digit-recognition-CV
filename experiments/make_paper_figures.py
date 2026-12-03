from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from sklearn.metrics import confusion_matrix

from experiments.corruptions import (
    blur,
    combined,
    invert,
    on_background,
    scale,
    translate,
    transparent,
)
from src.data import load_mnist

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RESULTS = PAPER / "results_full"
OUT = PAPER / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "v0_raw": "#c2410c",
    "v1_old": "#78716c",
    "v7_proposed": "#15803d",
    "v8_adaptive": "#1d4ed8",
}
LABELS = {
    "v0_raw": "V0 raw",
    "v1_old": "V1 conventional",
    "v7_proposed": "V7 Otsu",
    "v8_adaptive": "V8 adaptive",
}


def box(ax, x, y, width, height, text, facecolor, edgecolor="#1f2937"):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#111827",
        linespacing=1.25,
    )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color="#374151",
        )
    )


def make_system_figure():
    fig, ax = plt.subplots(figsize=(12, 2.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.5
    h = 0.42
    w = 0.12
    xs = [0.01, 0.155, 0.30, 0.445, 0.59, 0.735, 0.88]
    labels = [
        "Input\nimage",
        "Alpha\nflattening",
        "Polarity\nnormalization",
        "Adaptive\ngeometry",
        "28 x 28\nnormalized",
        "CNN\nclassifier",
        "Digit\nprediction",
    ]
    colors = [
        "#e5e7eb",
        "#dbeafe",
        "#dbeafe",
        "#dbeafe",
        "#e0f2fe",
        "#dcfce7",
        "#ffedd5",
    ]

    for x, label, color in zip(xs, labels, colors):
        box(ax, x, y - h / 2, w, h, label, color)
    for left, right in zip(xs[:-1], xs[1:]):
        arrow(ax, (left + w, y), (right, y))

    ax.text(
        0.51,
        0.09,
        "Geometry is bypassed when the input is already 28 x 28, centered, and correctly scaled.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#374151",
        style="italic",
    )
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_system.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def checkerboard(size: tuple[int, int], block: int = 4) -> Image.Image:
    width, height = size
    array = np.zeros((height, width, 3), dtype=np.uint8)
    for top in range(0, height, block):
        for left in range(0, width, block):
            value = 220 if ((left // block) + (top // block)) % 2 == 0 else 255
            array[top : top + block, left : left + block] = value
    return Image.fromarray(array, mode="RGB")


def to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        background = checkerboard(image.size).convert("RGBA")
        return Image.alpha_composite(background, image).convert("RGB")
    return image.convert("RGB")


def make_corruption_examples():
    (_, _), (x_test, y_test) = load_mnist()
    index = int(np.where(y_test == 5)[0][0])
    base = Image.fromarray((x_test[index, ..., 0] * 255).astype(np.uint8), mode="L")
    rng = np.random.default_rng(101)

    examples = [
        ("Clean", base),
        ("Inverted polarity", invert(base)),
        ("White background", on_background(base, (255, 255, 255))),
        ("Transparent", transparent(base)),
        ("Translation (4 px)", translate(base, 4, 4)),
        ("Scale (1.5x)", scale(base, 1.5)),
        ("Blur (2.0)", blur(base, 2.0)),
        ("Combined severe", combined(base, "severe", rng)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(10, 5.1))
    for ax, (title, image) in zip(axes.ravel(), examples):
        ax.imshow(np.asarray(to_rgb(image)))
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#d1d5db")
            spine.set_linewidth(0.8)
    fig.tight_layout(pad=0.6)
    fig.savefig(OUT / "fig_corruption_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_family_accuracy():
    summary = pd.read_csv(RESULTS / "summary.csv")
    summary = summary[summary["suite"] == "main"]
    families = {
        "Clean": {("clean", "none")},
        "Background": {
            ("polarity", "inverted"),
            ("background", "white"),
            ("background", "colored"),
        },
        "Transparency": {("transparency", "rgba")},
        "Geometry": {
            ("translation", "2px"),
            ("translation", "4px"),
            ("scale", "0.6x"),
            ("scale", "1.5x"),
            ("rotation", "10deg"),
            ("rotation", "15deg"),
        },
        "Sensor": {
            ("blur", "1.0"),
            ("blur", "2.0"),
            ("noise", "0.10"),
            ("noise", "0.30"),
            ("contrast", "0.5x"),
            ("contrast", "2.0x"),
            ("jpeg", "60"),
            ("jpeg", "20"),
        },
        "Occlusion": {("occlusion", "4px"), ("occlusion", "8px")},
        "Combined": {("combined", "mild"), ("combined", "severe")},
    }
    variants = ["v0_raw", "v1_old", "v7_proposed", "v8_adaptive"]
    family_names = list(families)
    values = np.zeros((len(variants), len(family_names)))
    for row_index, variant in enumerate(variants):
        for column_index, family in enumerate(family_names):
            selected = summary[
                (summary["variant"] == variant)
                & summary.apply(
                    lambda row: (row["condition"], row["severity"]) in families[family],
                    axis=1,
                )
            ]
            values[row_index, column_index] = selected["accuracy_mean"].mean() * 100

    x = np.arange(len(family_names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.2))
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(variants))
    for offset, variant in zip(offsets, variants):
        bars = ax.bar(
            x + offset,
            values[variants.index(variant)],
            width=width,
            color=COLORS[variant],
            label=LABELS[variant],
        )
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color="#374151",
            )

    ax.set_xticks(x, family_names)
    ax.set_ylabel("Mean accuracy (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(OUT / "fig_family_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_error_analysis():
    labels = np.load(RESULTS / "labels.npy")
    predictions = np.load(
        RESULTS / "predictions" / "main_v8_adaptive_combined_severe_101.npy"
    )
    matrix = confusion_matrix(labels, predictions, labels=range(10), normalize="true")

    per_class = pd.read_csv(RESULTS / "per_class.csv")
    per_class = per_class[
        (per_class["suite"] == "main")
        & (per_class["condition"] == "combined")
        & (per_class["severity"] == "severe")
    ]
    variants = ["v0_raw", "v1_old", "v7_proposed", "v8_adaptive"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    image = axes[0].imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_xticks(range(10), range(10))
    axes[0].set_yticks(range(10), range(10))
    axes[0].set_xlabel("Predicted digit")
    axes[0].set_ylabel("True digit")
    axes[0].set_title("(a) Confusion matrix for V8 (severe)")
    for row in range(10):
        for column in range(10):
            value = matrix[row, column]
            if value >= 0.01:
                axes[0].text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color="white" if value > 0.55 else "#111827",
                )
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.03)

    for variant in variants:
        selected = per_class[per_class["variant"] == variant]
        mean_f1 = selected.groupby("class_id")["f1"].mean().reindex(range(10))
        axes[1].plot(
            range(10),
            mean_f1.values,
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=COLORS[variant],
            label=LABELS[variant],
        )
    axes[1].set_xticks(range(10), range(10))
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Digit class")
    axes[1].set_ylabel("Mean F1")
    axes[1].set_title("(b) Per-class F1 under severe corruption")
    axes[1].grid(color="#e5e7eb", linewidth=0.8)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT / "fig_error_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_system_figure()
    make_corruption_examples()
    make_family_accuracy()
    make_error_analysis()
    print(f"Wrote figures to {OUT}")
