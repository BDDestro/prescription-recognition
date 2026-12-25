"""Shared pytest setup: make the project importable and provide sample images."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture()
def page_bgr() -> np.ndarray:
    """A synthetic 360 x 520 'prescription page': light paper with two dark bars."""
    page = np.full((360, 520, 3), 248, dtype=np.uint8)
    page[40:70, 60:220] = 20
    page[120:150, 80:300] = 20
    return page


@pytest.fixture()
def page_png(page_bgr: np.ndarray) -> bytes:
    import cv2

    ok, buffer = cv2.imencode(".png", page_bgr)
    assert ok
    return buffer.tobytes()
