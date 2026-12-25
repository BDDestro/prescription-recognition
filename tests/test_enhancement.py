"""Tests for core.enhancement - OpenCV decode, enhancement and encoding."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from core import enhancement
from core.enhancement import ImageError


def test_decode_image_png_roundtrip(page_bgr: np.ndarray, page_png: bytes) -> None:
    decoded = enhancement.decode_image(page_png)
    assert decoded.shape == page_bgr.shape
    assert np.array_equal(decoded, page_bgr)


def test_decode_image_jpeg(page_bgr: np.ndarray) -> None:
    raw = enhancement.to_jpeg_bytes(page_bgr, quality=95)
    decoded = enhancement.decode_image(raw)
    assert decoded.shape == page_bgr.shape
    assert float(np.abs(decoded.astype(int) - page_bgr.astype(int)).mean()) < 6.0


def test_decode_image_rejects_bad_input() -> None:
    with pytest.raises(ImageError, match="empty"):
        enhancement.decode_image(b"")
    with pytest.raises(ImageError, match="not a readable image"):
        enhancement.decode_image(b"this is definitely not an image")

    tiny = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ImageError, match="too small"):
        enhancement.decode_image(enhancement.encode_png(tiny))


def test_limit_working_size_keeps_aspect_ratio() -> None:
    big = np.zeros((1200, 3200, 3), dtype=np.uint8)
    small = enhancement.limit_working_size(big, max_side=1600)
    assert small.shape == (600, 1600, 3)

    already_small = np.full((50, 80, 3), 7, dtype=np.uint8)
    same = enhancement.limit_working_size(already_small, max_side=1600)
    assert same.shape == already_small.shape
    assert np.array_equal(same, already_small)


def _low_contrast_page() -> np.ndarray:
    """Gray-ish paper with a smooth lighting gradient and a faint dark stroke."""
    height, width = 200, 300
    gradient = np.tile(np.linspace(165, 205, width), (height, 1)).astype(np.uint8)
    page = cv2.merge([gradient, gradient, gradient])
    page[80:98, 40:260] = (140, 140, 140)  # faint stroke
    rng = np.random.default_rng(0)
    noise = rng.integers(-4, 5, size=page.shape, dtype=np.int16)
    return np.clip(page.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_enhance_image_shape_dtype_and_original_untouched() -> None:
    page = _low_contrast_page()
    before = page.copy()

    enhanced = enhancement.enhance_image(page)

    assert enhanced.shape == page.shape[:2]
    assert enhanced.dtype == np.uint8
    assert enhanced.ndim == 2
    assert np.array_equal(page, before), "the original image must never be modified"


def test_enhance_image_increases_contrast_on_faint_page() -> None:
    page = _low_contrast_page()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    enhanced = enhancement.enhance_image(page)  # default clip limit 2.0, h 10.0

    def spread(image: np.ndarray) -> float:
        return float(np.percentile(image, 97) - np.percentile(image, 3))

    # On this deterministic sample CLAHE widens the tone spread (64 -> ~74).
    assert spread(enhanced) > spread(gray) * 1.1
    # The stroke stays darker than the paper around it (handwriting preserved).
    assert enhanced[85:92, 60:240].mean() < enhanced[20:40, 60:240].mean()


def test_enhance_image_is_deterministic_and_accepts_gray_and_bgra() -> None:
    page = _low_contrast_page()
    first = enhancement.enhance_image(page)
    second = enhancement.enhance_image(page)
    assert np.array_equal(first, second)

    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    assert np.array_equal(enhancement.enhance_image(gray), first)

    bgra = cv2.cvtColor(page, cv2.COLOR_BGR2BGRA)
    assert enhancement.enhance_image(bgra).shape == gray.shape


def test_to_rgb_and_encoding_helpers() -> None:
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[..., 0] = 10  # blue
    bgr[..., 1] = 20  # green
    bgr[..., 2] = 30  # red
    rgb = enhancement.to_rgb(bgr)
    assert rgb.shape == (4, 6, 3)
    assert rgb[0, 0].tolist() == [30, 20, 10]

    gray = np.full((5, 7), 120, dtype=np.uint8)
    rgb_gray = enhancement.to_rgb(gray)
    assert rgb_gray.shape == (5, 7, 3)
    assert rgb_gray[0, 0].tolist() == [120, 120, 120]

    png = enhancement.encode_png(gray)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

    data_url = enhancement.to_data_url(gray)
    assert data_url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    assert raw[:2] == b"\xff\xd8"
