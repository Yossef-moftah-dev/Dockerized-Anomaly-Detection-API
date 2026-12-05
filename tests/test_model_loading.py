from pathlib import Path

from app.models.loader import ModelService


def test_missing_model_load_error(tmp_path):
    service = ModelService()
    missing = tmp_path / "missing.hdf5"
    service.load(missing)
    assert not service.is_loaded
    assert service.load_error == "The trained model artifact is missing."


def test_real_model_integration_skipped():
    import pytest

    pytest.skip("Genuine trained weights and artifact metadata are not present.")
