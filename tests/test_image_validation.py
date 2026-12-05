import numpy as np
import pytest

from app.models.inference import probability_result
from app.utils.image_processing import InvalidImageError, decode_and_preprocess
from tests.conftest import MockModel, jpg_bytes, png_bytes


def test_preprocessing_grayscale_rgb_and_jpeg():
    rgb = decode_and_preprocess(png_bytes(), 10 * 1024 * 1024)
    jpeg = decode_and_preprocess(jpg_bytes(), 10 * 1024 * 1024)
    for batch in (rgb, jpeg):
        assert batch.shape == (1, 300, 300, 1)
        assert batch.dtype == np.float32
        assert np.isfinite(batch).all()
        assert batch.min() >= 0.0
        assert batch.max() <= 1.0


def test_empty_image_rejected():
    with pytest.raises(InvalidImageError):
        decode_and_preprocess(b"", 1024)


def test_corrupted_image_rejected():
    with pytest.raises(InvalidImageError):
        decode_and_preprocess(b"not an image", 1024)


def test_corrupted_image_api_returns_400_without_model(client):
    response = client.post(
        "/predict",
        files={"file": ("bad.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400


def test_empty_image_api_returns_400_without_model(client):
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_oversized_image_rejected():
    with pytest.raises(InvalidImageError):
        decode_and_preprocess(png_bytes((1000, 1000)), 100)


def test_invalid_format_api(client, mock_model):
    response = client.post(
        "/predict",
        files={"file": ("bad.txt", b"plain text", "text/plain")},
    )
    assert response.status_code == 400


def test_probability_must_be_valid():
    model = MockModel(probability=1.2)
    with pytest.raises(ValueError):
        probability_result(model, np.zeros((1, 300, 300, 1)))
