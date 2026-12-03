from __future__ import annotations

from pathlib import Path

from PIL import Image
from tensorflow import keras

from .config import MODEL_PATH
from .data import preprocess_image


def load_model(path: Path = MODEL_PATH) -> keras.Model:
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train it first with: python -m src.train"
        )
    return keras.models.load_model(path)


def predict_image(model: keras.Model, image: Image.Image) -> tuple[int, float]:
    batch = preprocess_image(image)
    if not batch.any():
        raise ValueError("No digit detected in the image.")
    probabilities = model.predict(batch, verbose=0)[0]
    digit = int(probabilities.argmax())
    return digit, float(probabilities[digit])
