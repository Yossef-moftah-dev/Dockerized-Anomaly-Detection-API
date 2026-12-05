from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import get_settings
from app.models.loader import ModelUnavailableError, model_service
from app.services.explainability import ExplanationService, ExplanationUnavailableError
from app.services.prediction import predict
from app.utils.image_processing import InvalidImageError, decode_and_preprocess


router = APIRouter()


@router.get("/health")
def health():
    if model_service.is_loaded:
        return {"status": "healthy", "model_loaded": True}
    return {"status": "degraded", "model_loaded": False}


def _preprocess_upload(upload: UploadFile) -> object:
    settings = get_settings()
    try:
        content = upload.file.read(int(settings.max_upload_size_mb * 1024 * 1024) + 1)
    except Exception:
        raise HTTPException(status_code=400, detail="The uploaded image could not be read.")
    try:
        return decode_and_preprocess(content, int(settings.max_upload_size_mb * 1024 * 1024))
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/predict")
def predict_image(file: UploadFile = File(...)):
    image_batch = _preprocess_upload(file)
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="The trained model is unavailable.")
    settings = get_settings()
    try:
        return predict(image_batch, settings.classification_threshold).as_dict()
    except ModelUnavailableError:
        raise HTTPException(status_code=503, detail="The trained model is unavailable.")
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="The model produced an incompatible prediction result.")


@router.post("/explain")
def explain_image(file: UploadFile = File(...)):
    image_batch = _preprocess_upload(file)
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="The trained model is unavailable.")
    settings = get_settings()
    try:
        result = predict(image_batch, settings.classification_threshold)
    except ValueError:
        raise HTTPException(status_code=503, detail="The model produced an incompatible prediction result.")

    explanation = ExplanationService(settings.shap_background_path)
    try:
        attribution = explanation.compute_values(model_service.model, image_batch)
        heatmap = explanation.render_heatmap(image_batch, attribution)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="The model produced an incompatible prediction result.")
    except ExplanationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    response = result.as_dict()
    response.update(
        {
            "explanation_method": "SHAP DeepExplainer",
            "heatmap": heatmap,
        }
    )
    return response
