import pytest


def test_model_input_and_output_shapes():
    pytest.importorskip("tensorflow")
    from src.config import IMAGE_SIZE, NUM_CLASSES
    from src.model import build_model

    model = build_model()

    assert model.input_shape == (None, IMAGE_SIZE, IMAGE_SIZE, 1)
    assert model.output_shape == (None, NUM_CLASSES)
