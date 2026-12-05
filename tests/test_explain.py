import base64
import io

import numpy as np
from PIL import Image

from app.services.explainability import ExplanationService
from tests.conftest import png_bytes


def test_successful_controlled_explanation(client, mock_model, monkeypatch, tmp_path):
    background = np.zeros((2, 300, 300, 1), dtype=np.float32)
    background_path = tmp_path / "shap_background.npy"
    np.save(background_path, background)

    monkeypatch.setenv("SHAP_BACKGROUND_PATH", str(background_path))
    from app.core.config import get_settings
    get_settings.cache_clear()

    def compute_values(self, model, image_batch):
        return np.linspace(-1.0, 1.0, 300 * 300).reshape(300, 300)

    monkeypatch.setattr(ExplanationService, "compute_values", compute_values)

    response = client.post(
        "/explain",
        files={"file": ("sample.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["explanation_method"] == "SHAP DeepExplainer"
    png = base64.b64decode(body["heatmap"], validate=True)
    with Image.open(io.BytesIO(png)) as image:
        assert image.format == "PNG"
        assert image.size == (300, 300)


def test_missing_shap_background(client, mock_model, tmp_path, monkeypatch):
    monkeypatch.setenv("SHAP_BACKGROUND_PATH", str(tmp_path / "missing.npy"))
    from app.core.config import get_settings
    get_settings.cache_clear()

    response = client.post(
        "/explain",
        files={"file": ("sample.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 503
    assert "background" in response.json()["detail"].lower()
