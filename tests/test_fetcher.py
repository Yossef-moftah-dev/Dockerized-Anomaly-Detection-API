import io
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

import fetcher


def test_main_downloads_and_validates_pinned_outputs(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    requested_urls = []
    output_bytes = {
        fetcher.CLASS_NAMES_FILENAME: b'["def_front", "ok_front"]',
        fetcher.MODEL_FILENAME: b"model weights",
    }

    def fake_urlopen(url, timeout):
        requested_urls.append((url, timeout))
        filename = parse_qs(urlparse(url).query)["path"][0]
        return io.BytesIO(output_bytes[filename])

    monkeypatch.setattr(fetcher, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(fetcher, "urlopen", fake_urlopen)

    fetcher.main()

    assert (artifact_dir / fetcher.CLASS_NAMES_FILENAME).read_bytes() == output_bytes[
        fetcher.CLASS_NAMES_FILENAME
    ]
    assert (artifact_dir / fetcher.MODEL_FILENAME).read_bytes() == output_bytes[
        fetcher.MODEL_FILENAME
    ]
    assert [urlparse(url).path for url, _ in requested_urls] == [
        f"/code/out/{fetcher.SCRIPT_VERSION_ID}",
        f"/code/out/{fetcher.SCRIPT_VERSION_ID}",
    ]
    assert [parse_qs(urlparse(url).query)["path"][0] for url, _ in requested_urls] == [
        fetcher.CLASS_NAMES_FILENAME,
        fetcher.MODEL_FILENAME,
    ]


def test_main_fails_without_class_names_output(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "artifacts"

    def missing_output(url, timeout):
        raise HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(fetcher, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(fetcher, "urlopen", missing_output)

    with pytest.raises(RuntimeError, match="class_names.json.*HTTP 404"):
        fetcher.main()

    assert not (artifact_dir / fetcher.MODEL_FILENAME).exists()


def test_main_rejects_invalid_class_names_before_downloading_model(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    requested_filenames = []

    def invalid_class_names(url, timeout):
        filename = parse_qs(urlparse(url).query)["path"][0]
        requested_filenames.append(filename)
        return io.BytesIO(b"not json")

    monkeypatch.setattr(fetcher, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(fetcher, "urlopen", invalid_class_names)

    with pytest.raises(RuntimeError, match="class_names.json is not valid JSON"):
        fetcher.main()

    assert requested_filenames == [fetcher.CLASS_NAMES_FILENAME]
    assert not (artifact_dir / fetcher.MODEL_FILENAME).exists()
