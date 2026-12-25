"""OpenCV image helpers: decode uploads, enhance readability, encode results.

Enhancement only reduces noise and balances local contrast (denoising +
CLAHE) so faint pen strokes are easier for a person to see. It never
redraws, thins, sharpens or binarizes the strokes, and it never modifies the
original image array. The model is fed crops cut from the ORIGINAL image.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from config import (
    ALLOWED_UPLOAD_TYPES,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    DENOISE_STRENGTH,
    MAX_IMAGE_PIXELS,
    MAX_WORKING_SIDE,
)


class ImageError(ValueError):
    """Raised when an uploaded file is not a usable image."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into an OpenCV BGR image (uint8).

    OpenCV honours the EXIF orientation of phone photos, so pictures taken
    sideways still arrive upright.
    """
    if not data:
        raise ImageError("The uploaded file is empty.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageError(
            "That file is not a readable image. Please upload a PNG, JPG, WEBP or BMP."
        )
    height, width = image.shape[:2]
    if width < 8 or height < 8:
        raise ImageError("The image is too small to work with (minimum 8 x 8 pixels).")
    if width * height > MAX_IMAGE_PIXELS:
        raise ImageError(
            f"The image is too large ({width} x {height}). Maximum is "
            f"{MAX_IMAGE_PIXELS:,} pixels."
        )
    return image


def limit_working_size(image: np.ndarray, max_side: int = MAX_WORKING_SIDE) -> np.ndarray:
    """Scale a very large photo down so the app stays fast (aspect ratio kept)."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def enhance_image(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
    denoise_strength: float = DENOISE_STRENGTH,
) -> np.ndarray:
    """Return a new grayscale uint8 image with less noise and clearer contrast.

    Steps (same recipe as the training notebook's helper):
      1. convert to grayscale
      2. remove mild sensor noise with fast non-local-means denoising
      3. improve local contrast with CLAHE

    The input array is never modified; the result has the same height and width.
    """
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=float(denoise_strength),
        templateWindowSize=7,
        searchWindowSize=21,
    )
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
    return clahe.apply(denoised)


def encode_png(image: np.ndarray) -> bytes:
    """Encode an OpenCV image (BGR / gray) as PNG bytes."""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ImageError("Could not encode the image as PNG.")
    return buffer.tobytes()


def to_jpeg_bytes(image: np.ndarray, quality: int = 90) -> bytes:
    """Encode an OpenCV image as JPEG bytes (small, good for previews)."""
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ImageError("Could not encode the image as JPEG.")
    return buffer.tobytes()


def to_data_url(image: np.ndarray, quality: int = 90) -> str:
    """Encode an image as a 'data:image/jpeg;base64,...' string for the browser."""
    encoded = base64.b64encode(to_jpeg_bytes(image, quality=quality)).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV image (BGR, BGRA or grayscale) to RGB for display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


__all__ = [
    "ALLOWED_UPLOAD_TYPES",
    "ImageError",
    "decode_image",
    "encode_png",
    "enhance_image",
    "limit_working_size",
    "to_data_url",
    "to_jpeg_bytes",
    "to_rgb",
]
