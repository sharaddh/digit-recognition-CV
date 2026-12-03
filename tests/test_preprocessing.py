import numpy as np
from PIL import Image

from src.data import preprocess_image, preprocess_images


def test_preprocess_images_normalizes_and_adds_channel():
    images = np.full((2, 28, 28), 255, dtype=np.uint8)

    processed = preprocess_images(images)

    assert processed.shape == (2, 28, 28, 1)
    assert processed.dtype == np.float32
    assert processed.max() == 1.0


def test_preprocess_image_returns_model_input_shape():
    image = Image.new("L", (100, 100), 255)
    image.paste(0, (40, 40, 60, 60))

    processed = preprocess_image(image)

    assert processed.shape == (1, 28, 28, 1)
    assert processed.dtype == np.float32
    assert 0.0 <= processed.min() <= processed.max() <= 1.0
    assert processed.sum() > 0
