"""Tests for core.review - manual correction and summary helpers."""

from __future__ import annotations

from core import review


def _prediction(label: str = "Fexo", confidence: float = 2.8) -> dict:
    return {
        "label": label,
        "confidence": confidence,
        "top_k": [
            {"label": label, "confidence": confidence},
            {"label": "Odmon", "confidence": round(confidence - 0.1, 2)},
            {"label": "Az", "confidence": round(confidence - 0.2, 2)},
        ],
    }


def test_effective_label_prefers_non_empty_free_text() -> None:
    assert review.effective_label("Napa", "") == "Napa"
    assert review.effective_label("Napa", "   ") == "Napa"
    assert review.effective_label("Napa", "  Ace  ") == "Ace"
    assert review.effective_label("Napa", "Custom Name") == "Custom Name"
    assert review.effective_label("", "") == ""


def test_is_corrected_compares_final_name_with_prediction() -> None:
    assert review.is_corrected("Fexo", "", "Fexo") is False
    assert review.is_corrected("Napa", "", "Fexo") is True
    assert review.is_corrected("Fexo", "Napa", "Fexo") is True
    assert review.is_corrected("Napa", "", "Napa") is False


def test_confidence_band_thresholds() -> None:
    assert review.confidence_band(0.0) == "low"
    assert review.confidence_band(49.99) == "low"
    assert review.confidence_band(50.0) == "medium"
    assert review.confidence_band(79.99) == "medium"
    assert review.confidence_band(80.0) == "high"
    assert review.confidence_band(100.0) == "high"


def test_make_item_report_item_and_summarize() -> None:
    item = review.make_item(7, (10, 20, 110, 60), b"png-bytes", _prediction("Fexo", 2.8))
    assert item["id"] == 7
    assert item["box_px"] == (10, 20, 110, 60)
    assert item["crop_png"] == b"png-bytes"
    assert item["prediction"]["label"] == "Fexo"
    assert len(item["prediction"]["top_k"]) == 3

    unchanged = review.report_item(item, "Fexo", "")
    assert unchanged["final_label"] == "Fexo"
    assert unchanged["corrected"] is False
    assert unchanged["predicted_confidence"] == 2.8

    corrected = review.report_item(item, "Fexo", "Napa")
    assert corrected["final_label"] == "Napa"
    assert corrected["corrected"] is True

    dropdown_corrected = review.report_item(item, "Ace", "")
    assert dropdown_corrected["final_label"] == "Ace"
    assert dropdown_corrected["corrected"] is True

    item2 = review.make_item(8, (0, 0, 50, 30), b"x", _prediction("Napa", 90.0))
    reviewed = [review.report_item(item2, "Napa"), review.report_item(item, "Ace")]
    stats = review.summarize(reviewed)
    assert stats == {
        "total": 2,
        "corrected": 1,
        "unchanged": 1,
        "average_confidence": 46.4,
        "low_confidence": 1,
    }
    assert review.summarize([])["total"] == 0


def test_items_fingerprint_changes_only_with_the_list_content() -> None:
    item = review.make_item(1, (10, 20, 110, 60), b"crop-a", _prediction("Fexo", 2.8))
    other = review.make_item(2, (0, 0, 40, 20), b"crop-b", _prediction("Napa", 90.0))

    base = review.items_fingerprint([item])
    assert base == review.items_fingerprint([dict(item)])  # stable
    assert base != review.items_fingerprint([other])
    assert base != review.items_fingerprint([item, other])
    assert base != review.items_fingerprint([])

    # The CNN result is part of the list identity: a new prediction for the
    # same crop gives a different fingerprint.
    changed = review.make_item(1, (10, 20, 110, 60), b"crop-a", _prediction("Napa", 60.0))
    assert review.items_fingerprint([changed]) != base


def test_report_fingerprint_tracks_names_notes_and_report_inputs() -> None:
    item = review.make_item(1, (10, 20, 110, 60), b"crop-a", _prediction("Fexo", 2.8))
    reviewed = [review.report_item(item, "Fexo")]
    base_kwargs = dict(
        source_filename="rx.png",
        page_image_png=b"page",
        enhanced_image_png=b"enhanced",
        model_name="CNN",
        model_filename="a.keras + b.keras",
        num_classes=78,
        notes="Checked.",
    )
    base = review.report_fingerprint(reviewed, **base_kwargs)

    assert base == review.report_fingerprint(reviewed, **base_kwargs)  # stable
    assert base != review.report_fingerprint(
        [review.report_item(item, "Napa")], **base_kwargs
    )
    assert base != review.report_fingerprint(
        reviewed, **{**base_kwargs, "notes": "Changed notes."}
    )
    assert base != review.report_fingerprint(
        reviewed, **{**base_kwargs, "enhanced_image_png": None}
    )
    assert base != review.report_fingerprint(
        reviewed, **{**base_kwargs, "source_filename": "other.png"}
    )
