from app.models.loader import model_service


def test_health_model_unavailable(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "model_loaded": False}


def test_health_model_loaded(client, mock_model):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}
