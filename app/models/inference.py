from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    probability_defective: float
    probability_ok: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probability_defective": self.probability_defective,
            "probability_ok": self.probability_ok,
        }


def probability_result(model: Any, image_batch: np.ndarray, threshold: float = 0.5) -> PredictionResult:
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Classification threshold must be between 0 and 1.")

    output = np.asarray(model.predict(image_batch, verbose=0), dtype=np.float64)
    if output.shape != (image_batch.shape[0], 1):
        raise ValueError("Model output must have shape (batch_size, 1).")

    probability_ok = float(output[0, 0])
    if not np.isfinite(probability_ok) or not 0.0 <= probability_ok <= 1.0:
        raise ValueError("Model output must be finite and between 0 and 1.")

    probability_defective = 1.0 - probability_ok
    if probability_ok >= threshold:
        label = "OK"
        confidence = probability_ok
    else:
        label = "Defective"
        confidence = probability_defective

    return PredictionResult(
        label=label,
        confidence=float(confidence),
        probability_defective=float(probability_defective),
        probability_ok=float(probability_ok),
    )
