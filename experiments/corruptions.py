from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


def invert(image: Image.Image) -> Image.Image:
    return ImageOps.invert(image.convert("L"))


def on_background(image: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    mask = image.convert("L")
    canvas = Image.new("RGB", mask.size, color)
    canvas.paste((0, 0, 0), mask=mask)
    return canvas


def transparent(image: Image.Image) -> Image.Image:
    rgba = Image.new("RGBA", image.size, (0, 0, 0, 0))
    rgba.putalpha(image.convert("L"))
    return rgba


def translate(image: Image.Image, dx: int, dy: int) -> Image.Image:
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (1, 0, -dx, 0, 1, -dy),
        resample=Image.Resampling.BICUBIC,
        fillcolor=0,
    )


def scale(image: Image.Image, factor: float) -> Image.Image:
    width = max(1, round(image.width * factor))
    height = max(1, round(image.height * factor))
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas = Image.new("L", image.size, 0)
    canvas.paste(resized, ((image.width - width) // 2, (image.height - height) // 2))
    return canvas


def rotate(image: Image.Image, degrees: float, fill: int = 0) -> Image.Image:
    return image.rotate(
        degrees,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=fill,
    )


def blur(image: Image.Image, radius: float) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius))


def noise(
    image: Image.Image,
    sigma: float,
    rng: np.random.Generator,
) -> Image.Image:
    array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    array = np.clip(array + rng.normal(0.0, sigma, array.shape), 0.0, 1.0)
    return Image.fromarray(np.round(array * 255).astype(np.uint8), mode="L")


def contrast(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(image.convert("L")).enhance(factor)


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.convert("L").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("L").copy()


def occlude(
    image: Image.Image,
    size: int,
    rng: np.random.Generator,
) -> Image.Image:
    result = image.convert("L").copy()
    margin = 6
    high = max(margin, result.width - size - margin)
    left = int(rng.integers(margin, high + 1))
    top = int(rng.integers(margin, high + 1))
    ImageDraw.Draw(result).rectangle(
        (left, top, left + size, top + size),
        fill=0,
    )
    return result


def combined(
    image: Image.Image,
    severity: str,
    rng: np.random.Generator,
) -> Image.Image:
    if severity == "mild":
        angle, radius, sigma, quality = 8.0, 0.8, 0.05, 60
    elif severity == "severe":
        angle, radius, sigma, quality = 15.0, 1.8, 0.18, 25
    else:
        raise ValueError(f"Unknown severity: {severity}")

    result = invert(image)
    result = rotate(result, float(rng.uniform(-angle, angle)), fill=255)
    result = blur(result, radius)
    result = noise(result, sigma, rng)
    return jpeg(result, quality)
