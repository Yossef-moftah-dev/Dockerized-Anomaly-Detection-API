import pytest

from app.models.inference import probability_result
from tests.conftest import MockModel, png_bytes


def test_mock_prediction_contract(client, mock_model):
    response = client.post(
        "/predict",
        files={"file": ("sample.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "OK"
    assert body["probability_ok"] == pytest.approx(0.8)
    assert body["probability_defective"] == pytest.approx(0.2)
    assert body["confidence"] == pytest.approx(0.8)


def test_defective_probability_and_mapping():
    result = probability_result(MockModel(probability=0.2), __import__("numpy").zeros((1, 300, 300, 1)))
    assert result.label == "Defective"
    assert result.probability_ok == pytest.approx(0.2)
    assert result.probability_defective == pytest.approx(0.8)
    assert result.confidence == pytest.approx(0.8)


def test_predict_returns_503_when_model_missing(client):
    response = client.post(
        "/predict",
        files={"file": ("sample.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 503
