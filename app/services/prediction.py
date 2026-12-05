from app.models.inference import probability_result
from app.models.loader import model_service


def predict(image_batch, threshold: float = 0.5):
    return probability_result(model_service.model, image_batch, threshold)
