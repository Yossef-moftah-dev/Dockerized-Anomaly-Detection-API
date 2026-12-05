from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class ModelUnavailableError(RuntimeError):
    pass


class ModelCompatibilityError(RuntimeError):
    pass


class ModelService:
    """Loads and owns the production Keras model for the process lifetime."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._model_path: Path | None = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def model(self) -> Any:
        if self._model is None:
            raise ModelUnavailableError("The trained model artifact is unavailable.")
        return self._model

    def load(self, model_path: str | Path) -> None:
        path = Path(model_path)
        self._model_path = path
        self._load_error = None

        if not path.is_file():
            self._model = None
            self._load_error = "The trained model artifact is missing."
            return

        try:
            import tensorflow as tf

            model = tf.keras.models.load_model(str(path), compile=False)
        except Exception as exc:
            self._model = None
            self._load_error = "The trained model artifact could not be loaded."
            return

        try:
            input_shape = tuple(model.input_shape)
            output_shape = tuple(model.output_shape)
        except Exception:
            self._model = None
            self._load_error = "The model does not expose usable input/output shapes."
            return

        if input_shape != (None, 300, 300, 1):
            self._model = None
            self._load_error = "The model input shape is incompatible; expected (None, 300, 300, 1)."
            return
        if output_shape != (None, 1):
            self._model = None
            self._load_error = "The model output shape is incompatible; expected (None, 1)."
            return

        try:
            probe = np.zeros((1, 300, 300, 1), dtype=np.float32)
            output = np.asarray(model.predict(probe, verbose=0))
            if output.shape != (1, 1):
                raise ModelCompatibilityError
            value = float(output[0, 0])
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ModelCompatibilityError
        except Exception:
            self._model = None
            self._load_error = "The model produced an invalid inference probe result."
            return

        self._model = model

    def set_test_model(self, model: Any) -> None:
        """Inject a mock model only for tests."""
        self._model = model
        self._load_error = None

    def clear(self) -> None:
        self._model = None
        self._model_path = None
        self._load_error = None

    def close(self) -> None:
        self.clear()


model_service = ModelService()
