"""Tests for core.report - ReportLab PDF generation."""

from __future__ import annotations

import base64
import re
import zlib
from datetime import datetime

import cv2
import numpy as np

from core import enhancement, report


def _crop_png(seed: int = 0) -> bytes:
    image = np.full((44, 130, 3), 245, dtype=np.uint8)
    for offset in range(0, 110, 18 + seed):
        image[8:36, 8 + offset : 8 + offset + 7] = 15  # dark "strokes"
    return enhancement.encode_png(image)


def _pdf_text(pdf: bytes) -> str:
    """Extract visible text from ReportLab content streams (ASCII85 + Flate)."""
    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        data = match.group(1).rstrip(b"\r\n")
        decoded: bytes | None = None
        try:
            decoded = zlib.decompress(data)
        except zlib.error:
            try:
                decoded = zlib.decompress(base64.a85decode(data, adobe=True))
            except Exception:
                decoded = None
        if decoded is not None:
            chunks.append(decoded.decode("latin-1", "replace"))
    return "\n".join(chunks)


def _items() -> list[dict]:
    return [
        {
            "crop_png": _crop_png(0),
            "box_px": (10, 10, 140, 54),
            "predicted_label": "Fexo",
            "predicted_confidence": 2.8,
            "top_k": [
                {"label": "Fexo", "confidence": 2.8},
                {"label": "Odmon", "confidence": 2.7},
                {"label": "Az", "confidence": 2.6},
            ],
            "final_label": "Fexo",
            "corrected": False,
        },
        {
            "crop_png": _crop_png(1),
            "box_px": (200, 100, 330, 144),
            "predicted_label": "Odmon",
            "predicted_confidence": 41.25,
            "top_k": [
                {"label": "Odmon", "confidence": 41.25},
                {"label": "Napa", "confidence": 30.5},
                {"label": "Az", "confidence": 12.0},
            ],
            "final_label": "Napa",
            "corrected": True,
        },
    ]


def test_build_report_pdf_contains_items_corrections_and_notes(page_png: bytes) -> None:
    page = enhancement.decode_image(page_png)
    enhanced = enhancement.enhance_image(page)
    pdf = report.build_report_pdf(
        _items(),
        source_filename="prescription_01.jpg",
        page_image_png=page_png,
        enhanced_image_png=enhancement.encode_png(enhanced),
        model_name="sequential",
        model_filename="prescription_cnn_model.keras",
        num_classes=78,
        notes="Checked by reviewer.\nSecond line with brackets <ok> & accents cafe\u00e9.",
        generated_at=datetime(2026, 12, 20, 14, 30),
        report_id="TEST1234",
    )

    assert isinstance(pdf, bytes)
    assert pdf[:5] == b"%PDF-"
    assert pdf.rstrip().endswith(b"%%EOF")
    assert len(pdf) > 5000
    assert b"/Type /Page" in pdf

    text = _pdf_text(pdf)
    for expected in [
        "Prescription Recognition Report",
        "TEST1234",
        "prescription_01.jpg",
        "prescription_cnn_model.keras",
        "Fexo",
        "Odmon",
        "Napa",
        "Confirmed as CNN prediction",
        "Manually corrected by reviewer",
        "2.80%",
        "41.25%",
        "Top-3".replace("Top-3", "CNN top-3"),
        "Reviewer notes",
        "Checked by reviewer.",
        "Second line with brackets",
        "2 medicine entries",
        "1 manually corrected",
    ]:
        assert expected in text, f"missing text in PDF: {expected!r}"

    # No dosage / frequency content is ever invented by the report.
    lowered = text.lower()
    for forbidden in ["mg", "dosage:", "twice daily", "tablet"]:
        assert forbidden not in lowered


def test_build_report_pdf_handles_empty_items_warning_and_missing_images() -> None:
    pdf = report.build_report_pdf(
        [],
        source_filename="",
        page_image_png=None,
        enhanced_image_png=None,
        model_warning="Health check failed for testing.",
        notes="",
        generated_at=datetime(2026, 1, 2, 3, 4),
        report_id="EMPTY001",
    )
    assert pdf[:5] == b"%PDF-"
    assert pdf.rstrip().endswith(b"%%EOF")
    text = _pdf_text(pdf)
    assert "Model health warning" in text
    assert "No medicine crops were added" in text
    assert "EMPTY001" in text


def test_build_report_pdf_item_without_crop_image() -> None:
    items = [
        {
            "crop_png": None,
            "predicted_label": "Ace",
            "predicted_confidence": 12.5,
            "top_k": [{"label": "Ace", "confidence": 12.5}],
            "final_label": "Ace",
            "corrected": False,
        }
    ]
    pdf = report.build_report_pdf(items, source_filename="x.png", report_id="NOCROP01")
    assert pdf[:5] == b"%PDF-"
    text = _pdf_text(pdf)
    assert "no crop image" in text
    assert "Ace" in text
