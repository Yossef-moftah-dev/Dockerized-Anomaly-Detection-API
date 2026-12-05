import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import get_settings
from app.main import app
from app.models.loader import model_service


class MockModel:
    def __init__(self, probability: float = 0.8) -> None:
        self.probability = probability
        self.calls = 0

    def predict(self, image_batch, verbose=0):
        self.calls += 1
        return np.array([[self.probability]], dtype=np.float32)


def png_bytes(size=(320, 240), mode="RGB") -> bytes:
    image = Image.new(mode, size, color=(128, 128, 128) if mode == "RGB" else 128)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def jpg_bytes(size=(320, 240)) -> bytes:
    image = Image.new("RGB", size, color=(90, 120, 150))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


@pytest.fixture(autouse=True)
def reset_settings_and_model(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "artifacts/casting_product_detection.hdf5")
    monkeypatch.setenv("SHAP_BACKGROUND_PATH", "artifacts/shap_background.npy")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")
    monkeypatch.setenv("CLASSIFICATION_THRESHOLD", "0.5")
    monkeypatch.setenv("STRICT_MODEL_STARTUP", "false")
    get_settings.cache_clear()
    model_service.clear()
    yield
    model_service.clear()
    get_settings.cache_clear()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def mock_model():
    model = MockModel()
    model_service.set_test_model(model)
    return model
