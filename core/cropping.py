"""Turning a drag selection on the prescription page into pixel boxes and crops.

The crop widget reports a selection as four numbers between 0 and 1
(normalised coordinates). These helpers convert them to pixels on the working
image, check the box is sensible, and cut the crop as an independent copy.
"""

from __future__ import annotations

import numpy as np

MIN_BOX_PIXELS = 8


def normalized_to_pixels(
    box_norm: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert (x1, y1, x2, y2) in 0..1 to pixel coordinates."""
    x1, y1, x2, y2 = (float(value) for value in box_norm)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return (x1 * width, y1 * height, x2 * width, y2 * height)


def pixels_to_normalized(
    box_px: tuple[int, int, int, int] | list[int],
    width: int,
    height: int,
) -> dict[str, float]:
    """Convert a pixel box to the dict shape the crop widget expects."""
    x1, y1, x2, y2 = box_px
    return {
        "x1": round(x1 / width, 5),
        "y1": round(y1 / height, 5),
        "x2": round(x2 / width, 5),
        "y2": round(y2 / height, 5),
    }


def clamp_box(
    box_px: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
    min_size: int = MIN_BOX_PIXELS,
) -> tuple[int, int, int, int] | None:
    """Keep a pixel box inside the image. Returns None if it is too small."""
    x1, y1, x2, y2 = (int(round(float(value))) for value in box_px)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return (x1, y1, x2, y2)


def crop_from_normalized(
    image: np.ndarray,
    box_norm: dict[str, float],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cut one crop out of the ORIGINAL image using a normalised box.

    Returns (crop_copy, pixel_box). Raises ValueError if the box is too small.
    The crop is a copy, so nothing done to it can change the page image.
    """
    height, width = image.shape[:2]
    raw = (box_norm["x1"], box_norm["y1"], box_norm["x2"], box_norm["y2"])
    box = clamp_box(normalized_to_pixels(raw, width, height), width, height)
    if box is None:
        raise ValueError(
            "The selected area is too small. Drag a larger box around one medicine name."
        )
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2].copy(), box


def crop_from_pixels(
    image: np.ndarray,
    box_px: tuple[float, float, float, float] | list[float],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cut one crop out of the ORIGINAL image using pixel coordinates."""
    height, width = image.shape[:2]
    box = clamp_box(box_px, width, height)
    if box is None:
        raise ValueError(
            "The selected area is too small. Drag a larger box around one medicine name."
        )
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2].copy(), box
