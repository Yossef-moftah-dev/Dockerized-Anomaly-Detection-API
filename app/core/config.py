from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_path: Path = Field(
        default=Path("artifacts/casting_product_detection.hdf5"),
        validation_alias="MODEL_PATH",
    )
    shap_background_path: Path | None = Field(
        default=Path("artifacts/shap_background.npy"),
        validation_alias="SHAP_BACKGROUND_PATH",
    )
    max_upload_size_mb: float = Field(
        default=10.0,
        validation_alias="MAX_UPLOAD_SIZE_MB",
    )
    classification_threshold: float = Field(
        default=0.5,
        validation_alias="CLASSIFICATION_THRESHOLD",
    )
    strict_model_startup: bool = Field(
        default=False,
        validation_alias="STRICT_MODEL_STARTUP",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
