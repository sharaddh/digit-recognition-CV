from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .config import IMAGE_SIZE


def preprocess_images(images: np.ndarray) -> np.ndarray:
    images = images.astype(np.float32) / 255.0
    if images.ndim == 3:
        images = images[..., np.newaxis]
    return images


def load_mnist() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    from tensorflow import keras

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    return (
        (preprocess_images(x_train), y_train),
        (preprocess_images(x_test), y_test),
    )


def _flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode == "P" and "transparency" in image.info:
        image = image.convert("RGBA")
    if image.mode not in ("RGBA", "LA"):
        return image.convert("RGB")

    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    if alpha.min() == 255:
        return rgba.convert("RGB")

    visible = alpha > 0
    if not visible.any():
        return Image.new("RGB", rgba.size, "white")

    visible_mean = np.asarray(rgba.convert("RGB"), dtype=np.uint8)[visible].mean()
    background = "white" if visible_mean < 127 else "black"
    canvas = Image.new("RGBA", rgba.size, background)
    return Image.alpha_composite(canvas, rgba).convert("RGB")


def _otsu_threshold(array: np.ndarray) -> int:
    histogram = np.bincount(array.ravel(), minlength=256).astype(np.float64)
    total = array.size
    total_sum = np.dot(np.arange(256, dtype=np.float64), histogram)
    background_weight = 0.0
    background_sum = 0.0
    best_threshold = 0
    best_variance = 0.0

    for threshold in range(256):
        background_weight += histogram[threshold]
        if background_weight == 0:
            continue

        foreground_weight = total - background_weight
        if foreground_weight == 0:
            break

        background_sum += threshold * histogram[threshold]
        background_mean = background_sum / background_weight
        foreground_mean = (total_sum - background_sum) / foreground_weight
        variance = (
            background_weight
            * foreground_weight
            * (background_mean - foreground_mean) ** 2
        )
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold

    return best_threshold


def preprocess_image(image: Image.Image) -> np.ndarray:
    grayscale = ImageOps.autocontrast(
        _flatten_alpha(image).convert("L"),
        cutoff=1,
    )
    array = np.asarray(grayscale, dtype=np.uint8)

    threshold = _otsu_threshold(array)
    border = np.concatenate((array[0, :], array[-1, :], array[:, 0], array[:, -1]))
    background_is_light = np.median(border) > threshold
    ink = array <= threshold if background_is_light else array > threshold

    coordinates = np.argwhere(ink)
    if coordinates.size:
        top, left = coordinates.min(axis=0)
        bottom, right = coordinates.max(axis=0) + 1
        array = array[top:bottom, left:right]

    if background_is_light:
        array = 255 - array

    digit = Image.fromarray(array)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    canvas.paste(
        digit,
        ((IMAGE_SIZE - digit.width) // 2, (IMAGE_SIZE - digit.height) // 2),
    )
    return np.asarray(canvas, dtype=np.float32)[None, :, :, None] / 255.0
