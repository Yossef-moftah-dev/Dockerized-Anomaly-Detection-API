from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.api.routes import router
from app.models.loader import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    model_service.load(settings.model_path)
    if settings.strict_model_startup and not model_service.is_loaded:
        raise RuntimeError(model_service.load_error or "A trained model is required but unavailable.")
    yield
    model_service.close()


app = FastAPI(
    title="Dockerized Industrial Anomaly Detection API",
    description="Industrial casting defect detection using the original TensorFlow/Keras CNN.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
