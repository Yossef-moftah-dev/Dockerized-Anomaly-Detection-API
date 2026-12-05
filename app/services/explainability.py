from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


class ExplanationUnavailableError(RuntimeError):
    pass


class ExplanationService:
    def __init__(
        self,
        background_path: str | Path | None,
        shap_values_factory: Callable[[Any, np.ndarray, np.ndarray], Any] | None = None,
    ) -> None:
        self.background_path = Path(background_path) if background_path else None
        self._shap_values_factory = shap_values_factory

    def load_background(self) -> np.ndarray:
        if self.background_path is None or not self.background_path.is_file():
            raise ExplanationUnavailableError(
                "SHAP explanation is unavailable because the training-only background artifact is missing."
            )
        try:
            background = np.load(str(self.background_path), allow_pickle=False)
        except Exception:
            raise ExplanationUnavailableError("The SHAP background artifact could not be loaded.")

        if background.shape[1:] != (300, 300, 1):
            raise ExplanationUnavailableError(
                "The SHAP background dimensions are incompatible; expected (N, 300, 300, 1)."
            )
        if not np.issubdtype(background.dtype, np.number):
            raise ExplanationUnavailableError("The SHAP background must contain numeric values.")
        if not np.isfinite(background).all():
            raise ExplanationUnavailableError("The SHAP background contains non-finite values.")
        if background.size == 0:
            raise ExplanationUnavailableError("The SHAP background artifact is empty.")
        return np.asarray(background, dtype=np.float32)

    def compute_values(self, model: Any, image_batch: np.ndarray) -> np.ndarray:
        background = self.load_background()
        if self._shap_values_factory is not None:
            values = self._shap_values_factory(model, background, image_batch)
        else:
            try:
                import shap

                explainer = shap.DeepExplainer(model, background)
                values = explainer.shap_values(image_batch)
            except Exception:
                raise ExplanationUnavailableError(
                    "SHAP DeepExplainer could not compute the explanation for this TensorFlow/Keras model."
                )

        if isinstance(values, list):
            values = values[0] if values else np.empty((0,))
        attribution = np.asarray(values, dtype=np.float64).squeeze()
        while attribution.ndim > 2:
            attribution = np.mean(attribution, axis=-1)
        if attribution.shape != (300, 300):
            raise ExplanationUnavailableError(
                "SHAP returned attribution values with incompatible spatial dimensions."
            )
        if not np.isfinite(attribution).all():
            raise ExplanationUnavailableError("SHAP returned non-finite attribution values.")
        return attribution

    @staticmethod
    def render_heatmap(image_batch: np.ndarray, attribution: np.ndarray) -> str:
        source = np.asarray(image_batch[0, :, :, 0] * 255.0, dtype=np.uint8)
        source_rgb = np.dstack((source, source, source))

        absolute = np.abs(attribution)
        peak = float(np.max(absolute))
        if peak == 0.0:
            normalized = np.zeros_like(absolute)
        else:
            normalized = absolute / peak

        red = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
        blue = np.clip((1.0 - normalized) * 180.0, 0, 255).astype(np.uint8)
        heatmap = np.dstack((red, np.zeros_like(red), blue))
        blended = np.clip(source_rgb * 0.55 + heatmap * 0.45, 0, 255).astype(np.uint8)

        buffer = io.BytesIO()
        Image.fromarray(blended, mode="RGB").save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")
