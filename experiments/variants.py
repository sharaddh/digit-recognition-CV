from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from src.config import IMAGE_SIZE
from src.data import flatten_alpha, preprocess_image


VARIANT_LABELS = {
    "v0_raw": "Raw resize",
    "v1_old": "Old pipeline",
    "v2_no_alpha": "No alpha flattening",
    "v3_no_autocontrast": "No autocontrast",
    "v4_fixed_threshold": "Fixed threshold",
    "v5_no_polarity": "No polarity detection",
    "v6_no_centering": "No centering",
    "v7_proposed": "Proposed pipeline",
    "v8_adaptive": "Adaptive geometry pipeline",
}


def _normalize(array: np.ndarray) -> np.ndarray:
    return np.asarray(array, dtype=np.float32)[..., None] / 255.0


def _old_pipeline(image: Image.Image) -> np.ndarray:
    array = np.asarray(ImageOps.grayscale(image), dtype=np.uint8)

    if array.mean() > 127:
        array = 255 - array

    coordinates = np.argwhere(array > 20)
    if coordinates.size:
        top, left = coordinates.min(axis=0)
        bottom, right = coordinates.max(axis=0) + 1
        array = array[top:bottom, left:right]

    digit = Image.fromarray(array)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    canvas.paste(
        digit,
        ((IMAGE_SIZE - digit.width) // 2, (IMAGE_SIZE - digit.height) // 2),
    )
    return _normalize(np.asarray(canvas, dtype=np.uint8))


def _needs_geometry(
    image: Image.Image,
    ink: np.ndarray,
    tolerance: float = 3.0,
) -> bool:
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        return True

    coordinates = np.argwhere(ink)
    if not coordinates.size:
        return False

    top, left = coordinates.min(axis=0)
    bottom, right = coordinates.max(axis=0) + 1
    height = bottom - top
    width = right - left
    center_y = (top + bottom) / 2.0
    center_x = (left + right) / 2.0
    middle = IMAGE_SIZE / 2.0
    offset = max(abs(center_y - middle), abs(center_x - middle))
    longest = max(height, width)
    return offset > tolerance or longest > 22 or longest < 14


def _fit_longest_side(array: np.ndarray, target: int = 20) -> np.ndarray:
    height, width = array.shape
    factor = target / max(height, width)
    new_width = max(1, round(width * factor))
    new_height = max(1, round(height * factor))
    resized = Image.fromarray(array).resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8)


def _adaptive_pipeline(image: Image.Image, tolerance: float = 3.0) -> np.ndarray:
    array = np.asarray(flatten_alpha(image).convert("L"), dtype=np.uint8)
    border = np.concatenate((array[0, :], array[-1, :], array[:, 0], array[:, -1]))
    if np.median(border) > 127:
        array = 255 - array

    ink = array > 20
    if _needs_geometry(image, ink, tolerance):
        coordinates = np.argwhere(ink)
        if coordinates.size:
            top, left = coordinates.min(axis=0)
            bottom, right = coordinates.max(axis=0) + 1
            array = array[top:bottom, left:right]
        array = _fit_longest_side(array, 20)
        canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
        canvas.paste(
            Image.fromarray(array),
            (
                (IMAGE_SIZE - array.shape[1]) // 2,
                (IMAGE_SIZE - array.shape[0]) // 2,
            ),
        )
        array = np.asarray(canvas, dtype=np.uint8)

    return _normalize(array)


def apply_variant(image: Image.Image, variant: str) -> np.ndarray:
    if variant == "v0_raw":
        resized = image.convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS,
        )
        return _normalize(np.asarray(resized, dtype=np.uint8))

    if variant == "v1_old":
        return _old_pipeline(image)

    if variant == "v8_adaptive":
        return _adaptive_pipeline(image)

    options = {
        "v2_no_alpha": {"flatten": False},
        "v3_no_autocontrast": {"autocontrast": False},
        "v4_fixed_threshold": {"threshold_mode": "fixed", "fixed_threshold": 127},
        "v5_no_polarity": {"polarity": "light"},
        "v6_no_centering": {"center": False},
        "v7_proposed": {},
    }

    if variant not in options:
        raise ValueError(f"Unknown variant: {variant}")

    return preprocess_image(image, **options[variant])[0]
