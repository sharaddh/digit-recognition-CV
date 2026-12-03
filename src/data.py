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


def flatten_alpha(image: Image.Image) -> Image.Image:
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


def otsu_threshold(array: np.ndarray) -> int:
    histogram = np.bincount(array.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    if total == 0:
        return 0

    probabilities = histogram / total
    omega = np.cumsum(probabilities)
    mu = np.cumsum(probabilities * np.arange(256, dtype=np.float64))
    mu_total = mu[-1]
    denominator = omega * (1.0 - omega)
    numerator = (mu_total * omega - mu) ** 2
    variance = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    return int(np.argmax(variance))


def preprocess_image(
    image: Image.Image,
    *,
    flatten: bool = True,
    autocontrast: bool = True,
    threshold_mode: str = "otsu",
    fixed_threshold: int = 127,
    polarity: str = "auto",
    center: bool = True,
) -> np.ndarray:
    working = flatten_alpha(image) if flatten else image.convert("L")
    grayscale = working.convert("L")
    if autocontrast:
        grayscale = ImageOps.autocontrast(grayscale, cutoff=1)
    array = np.asarray(grayscale, dtype=np.uint8)

    if threshold_mode == "otsu":
        threshold = otsu_threshold(array)
    elif threshold_mode == "fixed":
        threshold = fixed_threshold
    else:
        raise ValueError(f"Unknown threshold mode: {threshold_mode}")

    if polarity == "auto":
        border = np.concatenate((array[0, :], array[-1, :], array[:, 0], array[:, -1]))
        background_is_light = np.median(border) > threshold
    elif polarity == "light":
        background_is_light = True
    elif polarity == "dark":
        background_is_light = False
    else:
        raise ValueError(f"Unknown polarity mode: {polarity}")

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
    if center:
        position = ((IMAGE_SIZE - digit.width) // 2, (IMAGE_SIZE - digit.height) // 2)
    else:
        position = (0, 0)
    canvas.paste(digit, position)
    return np.asarray(canvas, dtype=np.float32)[None, :, :, None] / 255.0
