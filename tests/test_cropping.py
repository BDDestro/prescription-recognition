"""Tests for core.cropping - normalised crop boxes to pixel crops."""

from __future__ import annotations

import numpy as np
import pytest

from core.cropping import (
    clamp_box,
    crop_from_normalized,
    crop_from_pixels,
    normalized_to_pixels,
    pixels_to_normalized,
)


def test_normalized_to_pixels_sorts_and_scales() -> None:
    assert normalized_to_pixels((0.5, 0.25, 0.25, 0.5), 200, 100) == (50.0, 25.0, 100.0, 50.0)
    assert normalized_to_pixels([0.1, 0.2, 0.3, 0.4], 100, 50) == pytest.approx((10.0, 10.0, 30.0, 20.0))


def test_clamp_box_keeps_box_inside_image_and_rejects_tiny_boxes() -> None:
    assert clamp_box((-10, -5, 50, 40), 100, 80) == (0, 0, 50, 40)
    assert clamp_box((90, 70, 500, 500), 100, 80) == (90, 70, 100, 80)
    assert clamp_box((40, 20, 10, 5), 100, 80) == (10, 5, 40, 20)  # swapped corners fixed
    assert clamp_box((10, 10, 12, 12), 100, 80) is None  # 2 x 2 px is too small
    assert clamp_box((200, 200, 250, 250), 100, 80) is None


def test_crop_from_normalized_cuts_exact_region_and_returns_a_copy(page_bgr: np.ndarray) -> None:
    box = {"x1": 0.10, "y1": 0.10, "x2": 0.44, "y2": 0.21}
    crop, box_px = crop_from_normalized(page_bgr, box)

    # 0.10*520=52, 0.44*520=228.8 -> 229 ; 0.10*360=36, 0.21*360=75.6 -> 76
    assert box_px == (52, 36, 229, 76)
    assert crop.shape == (40, 177, 3)
    assert np.array_equal(crop, page_bgr[36:76, 52:229])

    # It is a copy: painting on the crop cannot change the page.
    crop[:] = 0
    assert page_bgr[36:76, 52:229].mean() > 20


def test_crop_from_normalized_rejects_tiny_box(page_bgr: np.ndarray) -> None:
    with pytest.raises(ValueError, match="too small"):
        crop_from_normalized(page_bgr, {"x1": 0.5, "y1": 0.5, "x2": 0.501, "y2": 0.501})


def test_crop_from_pixels_and_normalized_roundtrip(page_bgr: np.ndarray) -> None:
    height, width = page_bgr.shape[:2]
    norm = pixels_to_normalized((60, 40, 220, 70), width, height)
    assert norm == {"x1": round(60 / width, 5), "y1": round(40 / height, 5),
                    "x2": round(220 / width, 5), "y2": round(70 / height, 5)}

    crop, box_px = crop_from_pixels(page_bgr, (60, 40, 220, 70))
    assert box_px == (60, 40, 220, 70)
    assert crop.shape == (30, 160, 3)
    assert int(crop.mean()) < 60  # mostly the dark bar

    crop2, _ = crop_from_normalized(page_bgr, norm)
    assert np.array_equal(crop, crop2)
