from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, precision_recall_fscore_support

from experiments.corruptions import (
    blur,
    combined,
    contrast,
    invert,
    jpeg,
    noise,
    occlude,
    on_background,
    rotate,
    scale,
    transparent,
    translate,
)
from experiments.variants import VARIANT_LABELS, apply_variant
from src.config import MODEL_PATH
from src.data import load_mnist
from src.predict import load_model

ConditionFn = Callable[[Image.Image, np.random.Generator], Image.Image]

MAIN_VARIANTS = ["v0_raw", "v1_old", "v7_proposed", "v8_adaptive"]
ABLATION_VARIANTS = [
    "v2_no_alpha",
    "v3_no_autocontrast",
    "v4_fixed_threshold",
    "v5_no_polarity",
    "v6_no_centering",
    "v7_proposed",
    "v8_adaptive",
]
ABLATION_CONDITIONS = {
    ("clean", "none"),
    ("polarity", "inverted"),
    ("transparency", "rgba"),
    ("contrast", "0.5x"),
    ("translation", "4px"),
    ("jpeg", "20"),
    ("combined", "severe"),
}

RESULT_FIELDS = [
    "suite",
    "variant",
    "variant_label",
    "condition",
    "severity",
    "seed",
    "n",
    "correct",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "prediction_file",
]
PER_CLASS_FIELDS = [
    "suite",
    "variant",
    "condition",
    "severity",
    "seed",
    "class_id",
    "precision",
    "recall",
    "f1",
    "support",
]


def build_conditions() -> list[tuple[str, str, ConditionFn, bool]]:
    return [
        ("clean", "none", lambda image, rng: image, False),
        ("polarity", "inverted", lambda image, rng: invert(image), False),
        ("background", "white", lambda image, rng: on_background(image, (255, 255, 255)), False),
        ("background", "colored", lambda image, rng: on_background(image, (214, 232, 240)), False),
        ("transparency", "rgba", lambda image, rng: transparent(image), False),
        ("translation", "2px", lambda image, rng: translate(image, 2, 2), False),
        ("translation", "4px", lambda image, rng: translate(image, 4, 4), False),
        ("scale", "0.6x", lambda image, rng: scale(image, 0.6), False),
        ("scale", "1.5x", lambda image, rng: scale(image, 1.5), False),
        ("rotation", "10deg", lambda image, rng: rotate(image, 10), False),
        ("rotation", "15deg", lambda image, rng: rotate(image, 15), False),
        ("blur", "1.0", lambda image, rng: blur(image, 1.0), False),
        ("blur", "2.0", lambda image, rng: blur(image, 2.0), False),
        ("noise", "0.10", lambda image, rng: noise(image, 0.10, rng), True),
        ("noise", "0.30", lambda image, rng: noise(image, 0.30, rng), True),
        ("contrast", "0.5x", lambda image, rng: contrast(image, 0.5), False),
        ("contrast", "2.0x", lambda image, rng: contrast(image, 2.0), False),
        ("jpeg", "60", lambda image, rng: jpeg(image, 60), False),
        ("jpeg", "20", lambda image, rng: jpeg(image, 20), False),
        ("occlusion", "4px", lambda image, rng: occlude(image, 4, rng), True),
        ("occlusion", "8px", lambda image, rng: occlude(image, 8, rng), True),
        ("combined", "mild", lambda image, rng: combined(image, "mild", rng), True),
        ("combined", "severe", lambda image, rng: combined(image, "severe", rng), True),
    ]


def append_row(path: Path, fields: list[str], row: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_condition(
    *,
    suite: str,
    condition: str,
    severity: str,
    corruption: ConditionFn,
    stochastic: bool,
    base_images: list[Image.Image],
    labels: np.ndarray,
    model,
    variants: list[str],
    output_dir: Path,
    batch_size: int,
) -> None:
    seeds = [101, 102, 103] if stochastic else [42]
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        predictions = {
            variant: np.empty(len(base_images), dtype=np.int16) for variant in variants
        }

        print(f"[{suite}] {condition}/{severity} seed={seed}", flush=True)

        for start in range(0, len(base_images), batch_size):
            end = min(start + batch_size, len(base_images))
            corrupted = [corruption(base_images[index], rng) for index in range(start, end)]

            for variant in variants:
                batch = np.stack(
                    [apply_variant(image, variant) for image in corrupted],
                    axis=0,
                )
                probabilities = model.predict(batch, verbose=0)
                predictions[variant][start:end] = probabilities.argmax(axis=1)

        for variant in variants:
            predicted = predictions[variant]
            correct = int((predicted == labels).sum())
            prediction_file = (
                prediction_dir
                / f"{suite}_{variant}_{condition}_{severity}_{seed}.npy"
            )
            np.save(prediction_file, predicted)

            append_row(
                output_dir / "robustness.csv",
                RESULT_FIELDS,
                {
                    "suite": suite,
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[variant],
                    "condition": condition,
                    "severity": severity,
                    "seed": seed,
                    "n": len(labels),
                    "correct": correct,
                    "accuracy": correct / len(labels),
                    "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),
                    "weighted_f1": f1_score(
                        labels,
                        predicted,
                        average="weighted",
                        zero_division=0,
                    ),
                    "prediction_file": str(prediction_file.relative_to(output_dir)),
                },
            )

            precision, recall, f1, support = precision_recall_fscore_support(
                labels,
                predicted,
                labels=range(10),
                zero_division=0,
            )
            for class_id in range(10):
                append_row(
                    output_dir / "per_class.csv",
                    PER_CLASS_FIELDS,
                    {
                        "suite": suite,
                        "variant": variant,
                        "condition": condition,
                        "severity": severity,
                        "seed": seed,
                        "class_id": class_id,
                        "precision": precision[class_id],
                        "recall": recall[class_id],
                        "f1": f1[class_id],
                        "support": support[class_id],
                    },
                )


def run_suite(
    *,
    suite: str,
    variants: list[str],
    conditions: list[tuple[str, str, ConditionFn, bool]],
    base_images: list[Image.Image],
    labels: np.ndarray,
    model,
    output_dir: Path,
    batch_size: int,
) -> None:
    for condition, severity, corruption, stochastic in conditions:
        run_condition(
            suite=suite,
            condition=condition,
            severity=severity,
            corruption=corruption,
            stochastic=stochastic,
            base_images=base_images,
            labels=labels,
            model=model,
            variants=variants,
            output_dir=output_dir,
            batch_size=batch_size,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run robustness experiments.")
    parser.add_argument("--suite", choices=["main", "ablation", "all"], default="main")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=Path("paper/results"))
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--conditions", type=str, default="")
    parser.add_argument("--variants", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    (_, _), (x_test, y_test) = load_mnist()
    images = (x_test[..., 0] * 255).astype(np.uint8)
    if args.limit > 0:
        images = images[: args.limit]
        y_test = y_test[: args.limit]

    labels = np.asarray(y_test, dtype=np.int64)
    np.save(args.output_dir / "labels.npy", labels)
    base_images = [Image.fromarray(image, mode="L") for image in images]
    model = load_model(args.model)

    conditions = build_conditions()
    if args.conditions:
        names = {name.strip() for name in args.conditions.split(",") if name.strip()}
        conditions = [item for item in conditions if item[0] in names]

    main_variants = MAIN_VARIANTS
    ablation_variants = ABLATION_VARIANTS
    if args.variants:
        selected = {name.strip() for name in args.variants.split(",") if name.strip()}
        main_variants = [variant for variant in main_variants if variant in selected]
        ablation_variants = [
            variant for variant in ablation_variants if variant in selected
        ]

    if args.suite in ("main", "all"):
        run_suite(
            suite="main",
            variants=main_variants,
            conditions=conditions,
            base_images=base_images,
            labels=labels,
            model=model,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
        )

    if args.suite in ("ablation", "all"):
        ablation_conditions = [
            item for item in conditions if (item[0], item[1]) in ABLATION_CONDITIONS
        ]
        run_suite(
            suite="ablation",
            variants=ablation_variants,
            conditions=ablation_conditions,
            base_images=base_images,
            labels=labels,
            model=model,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
