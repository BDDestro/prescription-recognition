"""Pure helpers for the human-review step (no Streamlit, easy to test).

Each item in the medicine list keeps two things side by side:
  * what the CNN predicted (label + confidence + top-3), and
  * what the human reviewer finally accepts (dropdown choice, or free text).

The fingerprint helpers let the app notice when the prepared PDF report no
longer matches the current medicine list, reviewer choices or notes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from config import CONFIDENCE_LOW, CONFIDENCE_MEDIUM


def effective_label(selected_label: str, custom_label: str = "") -> str:
    """The free-text correction wins when it is filled in, otherwise the dropdown."""
    custom = (custom_label or "").strip()
    return custom if custom else (selected_label or "").strip()


def is_corrected(
    selected_label: str, custom_label: str, predicted_label: str
) -> bool:
    """True when the human-chosen name differs from the CNN prediction."""
    return effective_label(selected_label, custom_label) != predicted_label


def confidence_band(confidence: float) -> str:
    """Classify a confidence percentage as 'low', 'medium' or 'high'."""
    if confidence < CONFIDENCE_LOW:
        return "low"
    if confidence < CONFIDENCE_MEDIUM:
        return "medium"
    return "high"


def make_item(
    item_id: int,
    box_px: tuple[int, int, int, int],
    crop_png: bytes,
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """Create one medicine-list entry after the CNN has predicted its crop."""
    return {
        "id": int(item_id),
        "box_px": tuple(int(value) for value in box_px),
        "crop_png": crop_png,
        "prediction": {
            "label": prediction["label"],
            "confidence": float(prediction["confidence"]),
            "top_k": list(prediction.get("top_k", [])),
        },
    }


def report_item(item: dict[str, Any], final_label: str, custom_label: str = "") -> dict[str, Any]:
    """Flatten one reviewed item into the shape the PDF report expects."""
    prediction = item["prediction"]
    predicted_label = prediction["label"]
    final = effective_label(final_label, custom_label)
    return {
        "crop_png": item.get("crop_png"),
        "box_px": item.get("box_px"),
        "predicted_label": predicted_label,
        "predicted_confidence": float(prediction["confidence"]),
        "top_k": list(prediction.get("top_k", [])),
        "final_label": final,
        "corrected": final != predicted_label,
    }


def summarize(reviewed_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals shown above the review list and in the PDF header."""
    total = len(reviewed_items)
    corrected = sum(1 for item in reviewed_items if item["corrected"])
    confidences = [float(item["predicted_confidence"]) for item in reviewed_items]
    average = sum(confidences) / total if total else 0.0
    low = sum(
        1 for value in confidences if confidence_band(value) == "low"
    )
    return {
        "total": total,
        "corrected": corrected,
        "unchanged": total - corrected,
        "average_confidence": round(average, 2),
        "low_confidence": low,
    }


def _bytes_digest(data: bytes | bytearray | memoryview | None) -> str | None:
    """Short, stable fingerprint of binary content (crop / page PNG bytes)."""
    if data is None:
        return None
    return hashlib.sha256(bytes(data)).hexdigest()


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _top_k_payload(top_k: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [
        {"label": str(entry.get("label", "")), "confidence": float(entry.get("confidence", 0.0))}
        for entry in (top_k or [])
    ]


def items_fingerprint(items: list[dict[str, Any]]) -> str:
    """Fingerprint of the medicine list itself (which crops exist + CNN results).

    A different value means an item was added or removed, so a PDF report that
    was prepared earlier no longer describes the list.
    """
    payload = [
        {
            "id": item.get("id"),
            "box_px": [int(value) for value in (item.get("box_px") or ())],
            "crop_png": _bytes_digest(item.get("crop_png")),
            "predicted_label": str(item["prediction"].get("label", "")),
            "predicted_confidence": float(item["prediction"].get("confidence", 0.0)),
        }
        for item in items
    ]
    return _digest(payload)


def report_fingerprint(
    reviewed_items: list[dict[str, Any]],
    *,
    source_filename: str = "",
    page_image_png: bytes | None = None,
    enhanced_image_png: bytes | None = None,
    model_name: str = "",
    model_filename: str = "",
    num_classes: int | None = None,
    notes: str = "",
    model_warning: str | None = None,
) -> str:
    """Fingerprint of everything that goes into the PDF report.

    The accepted keyword arguments mirror ``core.report.build_report_pdf`` so
    the app can pass the exact same inputs to both. When the result differs
    from the fingerprint a prepared report was built from, the report must be
    (re)generated before it is offered for download.
    """
    payload = {
        "items": [
            {
                "box_px": [int(value) for value in (item.get("box_px") or ())],
                "crop_png": _bytes_digest(item.get("crop_png")),
                "predicted_label": str(item.get("predicted_label", "")),
                "predicted_confidence": float(item.get("predicted_confidence", 0.0)),
                "top_k": _top_k_payload(item.get("top_k")),
                "final_label": str(item.get("final_label", "")),
                "corrected": bool(item.get("corrected")),
            }
            for item in reviewed_items
        ],
        "source_filename": source_filename or "",
        "page_image_png": _bytes_digest(page_image_png),
        "enhanced_image_png": _bytes_digest(enhanced_image_png),
        "model_name": model_name or "",
        "model_filename": model_filename or "",
        "num_classes": num_classes,
        "notes": notes or "",
        "model_warning": model_warning or None,
    }
    return _digest(payload)
