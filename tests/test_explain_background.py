import numpy as np
import pytest

from app.services.explainability import ExplanationService, ExplanationUnavailableError


def test_missing_background_raises(tmp_path):
    service = ExplanationService(tmp_path / "missing.npy")
    with pytest.raises(ExplanationUnavailableError):
        service.load_background()


def test_background_dimensions_and_values(tmp_path):
    good = np.zeros((3, 300, 300, 1), dtype=np.float32)
    path = tmp_path / "background.npy"
    np.save(path, good)
    assert ExplanationService(path).load_background().shape == (3, 300, 300, 1)

    bad = np.full((3, 300, 300, 1), np.nan, dtype=np.float32)
    np.save(path, bad)
    with pytest.raises(ExplanationUnavailableError):
        ExplanationService(path).load_background()
