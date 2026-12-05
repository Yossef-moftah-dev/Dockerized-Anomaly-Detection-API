from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImageError(ValueError):
    pass


def decode_and_preprocess(image_bytes: bytes, max_bytes: int) -> np.ndarray:
    if not image_bytes:
        raise InvalidImageError("The uploaded image is empty.")
    if len(image_bytes) > max_bytes:
        raise InvalidImageError("The uploaded image exceeds the configured size limit.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError, ValueError):
        raise InvalidImageError("The uploaded file is not a valid JPG or PNG image.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise InvalidImageError("Only JPG and PNG images are supported.")
            grayscale = ImageOps.exif_transpose(image).convert("L")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise InvalidImageError("The uploaded file is corrupted or invalid.")

    resized = grayscale.resize((300, 300), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return array[np.newaxis, :, :, np.newaxis]
