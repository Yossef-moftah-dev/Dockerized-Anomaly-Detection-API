import json
import shutil
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

SCRIPT_VERSION_ID = 378330198
NOTEBOOK_OUTPUT_URL = f"https://www.kaggle.com/code/out/{SCRIPT_VERSION_ID}"
ARTIFACT_DIR = Path("artifacts")
MODEL_FILENAME = "casting_product_detection.hdf5"
CLASS_NAMES_FILENAME = "class_names.json"


def download_output(filename: str, destination: Path) -> None:
    output_url = f"{NOTEBOOK_OUTPUT_URL}?path={quote(filename, safe='')}"
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".download",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(output_url, timeout=60) as response:
                shutil.copyfileobj(response, temporary_file)

        if temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Kaggle returned an empty output for {filename}.")

        temporary_path.replace(destination)
    except HTTPError as error:
        raise RuntimeError(
            f"Could not download {filename} from Kaggle notebook version "
            f"{SCRIPT_VERSION_ID} (HTTP {error.code}). Confirm the output exists "
            "and the notebook version is publicly accessible."
        ) from error
    except TimeoutError as error:
        raise RuntimeError(
            f"Timed out while downloading {filename} from Kaggle notebook "
            f"version {SCRIPT_VERSION_ID}."
        ) from error
    except URLError as error:
        raise RuntimeError(
            f"Could not reach Kaggle while downloading {filename}: {error.reason}"
        ) from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def validate_class_names(path: Path) -> None:
    try:
        class_names = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{path} is not valid JSON.") from error

    if not isinstance(class_names, (dict, list)) or not class_names:
        raise RuntimeError(f"{path} must contain a non-empty JSON object or array.")


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    class_names_path = ARTIFACT_DIR / CLASS_NAMES_FILENAME
    model_path = ARTIFACT_DIR / MODEL_FILENAME

    download_output(CLASS_NAMES_FILENAME, class_names_path)
    validate_class_names(class_names_path)
    download_output(MODEL_FILENAME, model_path)

    print("Downloaded model artifacts:")
    print(f"- {model_path}")
    print(f"- {class_names_path}")


if __name__ == "__main__":
    main()
