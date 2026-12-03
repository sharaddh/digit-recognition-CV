from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from experiments.variants import VARIANT_LABELS

MAIN_VARIANTS = ["v0_raw", "v1_old", "v7_proposed", "v8_adaptive"]
ABLATION_VARIANTS = [
    "v2_no_alpha",
    "v3_no_autocontrast",
    "v4_fixed_threshold",
    "v5_no_polarity",
    "v6_no_centering",
    "v7_proposed",
]
CONDITION_ORDER = [
    ("clean", "none"),
    ("polarity", "inverted"),
    ("background", "white"),
    ("background", "colored"),
    ("transparency", "rgba"),
    ("translation", "2px"),
    ("translation", "4px"),
    ("scale", "0.6x"),
    ("scale", "1.5x"),
    ("rotation", "10deg"),
    ("rotation", "15deg"),
    ("blur", "1.0"),
    ("blur", "2.0"),
    ("noise", "0.10"),
    ("noise", "0.30"),
    ("contrast", "0.5x"),
    ("contrast", "2.0x"),
    ("jpeg", "60"),
    ("jpeg", "20"),
    ("occlusion", "4px"),
    ("occlusion", "8px"),
    ("combined", "mild"),
    ("combined", "severe"),
]
CONDITION_INDEX = {item: index for index, item in enumerate(CONDITION_ORDER)}

SUMMARY_FIELDS = [
    "suite",
    "variant",
    "variant_label",
    "condition",
    "severity",
    "seeds",
    "accuracy_mean",
    "accuracy_std",
    "macro_f1_mean",
    "macro_f1_std",
    "ci_low",
    "ci_high",
    "total_correct",
    "total_n",
]


def wilson_interval(correct: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.96
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * np.sqrt(
            proportion * (1 - proportion) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def load_results(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["seed"] = int(row["seed"])
            row["n"] = int(row["n"])
            row["correct"] = int(row["correct"])
            row["accuracy"] = float(row["accuracy"])
            row["macro_f1"] = float(row["macro_f1"])
            row["weighted_f1"] = float(row["weighted_f1"])
            rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["suite"], row["variant"], row["condition"], row["severity"])
        groups[key].append(row)

    summary = []
    for (suite, variant, condition, severity), group in groups.items():
        accuracies = np.array([row["accuracy"] for row in group])
        macro_f1 = np.array([row["macro_f1"] for row in group])
        correct = sum(row["correct"] for row in group)
        total = sum(row["n"] for row in group)
        ci_low, ci_high = wilson_interval(correct, total)
        summary.append(
            {
                "suite": suite,
                "variant": variant,
                "variant_label": VARIANT_LABELS[variant],
                "condition": condition,
                "severity": severity,
                "seeds": len(group),
                "accuracy_mean": float(accuracies.mean()),
                "accuracy_std": float(accuracies.std(ddof=0)),
                "macro_f1_mean": float(macro_f1.mean()),
                "macro_f1_std": float(macro_f1.std(ddof=0)),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "total_correct": int(correct),
                "total_n": int(total),
            }
        )

    summary.sort(
        key=lambda row: (
            row["suite"],
            MAIN_VARIANTS.index(row["variant"])
            if row["variant"] in MAIN_VARIANTS
            else ABLATION_VARIANTS.index(row["variant"]),
            CONDITION_INDEX.get((row["condition"], row["severity"]), 999),
        )
    )
    return summary


def write_summary(path: Path, summary: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)


def format_cell(row: dict | None) -> str:
    if row is None:
        return "—"
    mean = row["accuracy_mean"] * 100
    std = row["accuracy_std"] * 100
    if row["seeds"] > 1:
        return f"{mean:.2f} ± {std:.2f}"
    return f"{mean:.2f}"


def write_table(
    path: Path,
    summary: list[dict],
    suite: str,
    variants: list[str],
    title: str,
) -> None:
    selected = [row for row in summary if row["suite"] == suite]
    pairs = sorted(
        {(row["condition"], row["severity"]) for row in selected},
        key=lambda item: CONDITION_INDEX.get(item, 999),
    )
    lookup = {
        (row["condition"], row["severity"], row["variant"]): row for row in selected
    }

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "severity", *variants])
        for condition, severity in pairs:
            writer.writerow(
                [
                    condition,
                    severity,
                    *[
                        format_cell(lookup.get((condition, severity, variant)))
                        for variant in variants
                    ],
                ]
            )

    markdown_path = path.with_suffix(".md")
    with markdown_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        handle.write(
            "| Condition | Severity | "
            + " | ".join(VARIANT_LABELS[variant] for variant in variants)
            + " |\n"
        )
        handle.write("|---|---|" + "---|" * len(variants) + "\n")
        for condition, severity in pairs:
            handle.write(
                f"| {condition} | {severity} | "
                + " | ".join(
                    format_cell(lookup.get((condition, severity, variant)))
                    for variant in variants
                )
                + " |\n"
            )


def plot_main_accuracy(summary: list[dict], figures_dir: Path) -> None:
    selected = [row for row in summary if row["suite"] == "main"]
    pairs = sorted(
        {(row["condition"], row["severity"]) for row in selected},
        key=lambda item: CONDITION_INDEX.get(item, 999),
    )
    lookup = {
        (row["condition"], row["severity"], row["variant"]): row for row in selected
    }

    y_positions = np.arange(len(pairs))
    bar_height = 0.2
    colors = {
        "v0_raw": "#c2410c",
        "v1_old": "#a8a29e",
        "v7_proposed": "#166534",
        "v8_adaptive": "#1d4ed8",
    }

    fig, ax = plt.subplots(figsize=(9, 11))
    offsets = np.linspace(-1.5 * bar_height, 1.5 * bar_height, len(MAIN_VARIANTS))
    for offset, variant in zip(offsets, MAIN_VARIANTS):
        values = [
            (lookup.get((condition, severity, variant)) or {"accuracy_mean": 0})[
                "accuracy_mean"
            ]
            * 100
            for condition, severity in pairs
        ]
        ax.barh(
            y_positions + offset * bar_height,
            values,
            height=bar_height,
            color=colors[variant],
            label=VARIANT_LABELS[variant],
        )

    ax.set_yticks(
        y_positions,
        [f"{condition} / {severity}" for condition, severity in pairs],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 105)
    ax.set_title("Accuracy under input corruptions")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_accuracy_by_condition.png", dpi=300)
    plt.close(fig)


def plot_ablation(summary: list[dict], figures_dir: Path) -> None:
    panels = [("combined", "severe"), ("transparency", "rgba")]
    colors = [
        "#a8a29e",
        "#a8a29e",
        "#a8a29e",
        "#a8a29e",
        "#a8a29e",
        "#166534",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (condition, severity) in zip(axes, panels):
        selected = [
            row
            for row in summary
            if row["suite"] == "ablation"
            and row["condition"] == condition
            and row["severity"] == severity
        ]
        lookup = {row["variant"]: row for row in selected}
        values = [
            (lookup.get(variant) or {"accuracy_mean": 0})["accuracy_mean"] * 100
            for variant in ABLATION_VARIANTS
        ]
        labels = [
            VARIANT_LABELS[variant].replace(" ", "\n", 1)
            for variant in ABLATION_VARIANTS
        ]
        ax.bar(range(len(values)), values, color=colors)
        ax.set_xticks(range(len(values)), labels, rotation=35, ha="right")
        ax.set_ylim(0, 105)
        ax.set_title(f"{condition} / {severity}")
        ax.set_ylabel("Accuracy (%)")

    fig.suptitle("Preprocessing component ablation")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_ablation.png", dpi=300)
    plt.close(fig)


def load_per_class(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row["seed"] = int(row["seed"])
            row["class_id"] = int(row["class_id"])
            row["f1"] = float(row["f1"])
            row["precision"] = float(row["precision"])
            row["recall"] = float(row["recall"])
            rows.append(row)
    return rows


def plot_per_class(per_class_rows: list[dict], figures_dir: Path) -> None:
    selected = [
        row
        for row in per_class_rows
        if row["suite"] == "main"
        and row["condition"] == "combined"
        and row["severity"] == "severe"
        and row["variant"] in MAIN_VARIANTS
    ]
    grouped = defaultdict(list)
    for row in selected:
        grouped[(row["variant"], row["class_id"])].append(row["f1"])

    matrix = np.zeros((len(MAIN_VARIANTS), 10))
    for (variant, class_id), values in grouped.items():
        matrix[MAIN_VARIANTS.index(variant), class_id] = float(np.mean(values))

    fig, ax = plt.subplots(figsize=(9, 3.5))
    image = ax.imshow(matrix, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(10), [str(value) for value in range(10)])
    ax.set_yticks(range(len(MAIN_VARIANTS)), [VARIANT_LABELS[v] for v in MAIN_VARIANTS])
    ax.set_xlabel("Digit class")
    ax.set_title("Per-class F1 on severe combined corruption")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.6 else "#1c1917",
                fontsize=8,
            )
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_per_class_f1.png", dpi=300)
    plt.close(fig)


def mcnemar(labels: np.ndarray, baseline: np.ndarray, proposed: np.ndarray) -> tuple[int, int, float]:
    baseline_correct = baseline == labels
    proposed_correct = proposed == labels
    only_baseline = int(np.sum(baseline_correct & ~proposed_correct))
    only_proposed = int(np.sum(~baseline_correct & proposed_correct))
    discordant = only_baseline + only_proposed
    p_value = (
        1.0
        if discordant == 0
        else float(binomtest(only_baseline, discordant, 0.5).pvalue)
    )
    return only_baseline, only_proposed, p_value


def write_mcnemar(
    results: list[dict],
    labels: np.ndarray,
    output_dir: Path,
) -> None:
    pairs_to_test = [("transparency", "rgba"), ("combined", "severe")]
    rows = []
    for condition, severity in pairs_to_test:
        selected = [
            row
            for row in results
            if row["suite"] == "main"
            and row["condition"] == condition
            and row["severity"] == severity
        ]
        for seed in sorted({row["seed"] for row in selected}):
            seed_rows = {row["variant"]: row for row in selected if row["seed"] == seed}
            for proposed_variant in ("v7_proposed", "v8_adaptive"):
                if proposed_variant not in seed_rows:
                    continue
                proposed = np.load(
                    output_dir / seed_rows[proposed_variant]["prediction_file"]
                )
                for baseline_variant in ("v0_raw", "v1_old"):
                    if baseline_variant not in seed_rows:
                        continue
                    baseline = np.load(
                        output_dir / seed_rows[baseline_variant]["prediction_file"]
                    )
                    only_baseline, only_proposed, p_value = mcnemar(
                        labels,
                        baseline,
                        proposed,
                    )
                    rows.append(
                        {
                            "condition": condition,
                            "severity": severity,
                            "seed": seed,
                            "baseline": baseline_variant,
                            "proposed": proposed_variant,
                            "only_baseline_correct": only_baseline,
                            "only_proposed_correct": only_proposed,
                            "p_value": p_value,
                        }
                    )

    if not rows:
        return

    with (output_dir / "mcnemar.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze robustness results.")
    parser.add_argument("--results-dir", type=Path, default=Path("paper/results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_results(args.results_dir / "robustness.csv")
    summary = aggregate(rows)
    write_summary(args.results_dir / "summary.csv", summary)

    write_table(
        args.results_dir / "table_main.csv",
        summary,
        "main",
        MAIN_VARIANTS,
        "Main robustness results",
    )
    write_table(
        args.results_dir / "table_ablation.csv",
        summary,
        "ablation",
        ABLATION_VARIANTS,
        "Preprocessing ablation",
    )

    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_main_accuracy(summary, figures_dir)
    plot_ablation(summary, figures_dir)

    per_class_path = args.results_dir / "per_class.csv"
    if per_class_path.exists():
        plot_per_class(load_per_class(per_class_path), figures_dir)

    labels_path = args.results_dir / "labels.npy"
    if labels_path.exists():
        write_mcnemar(rows, np.load(labels_path), args.results_dir)


if __name__ == "__main__":
    main()
