"""End-to-end smoke tests of the Streamlit app using streamlit.testing.v1.AppTest.

AppTest runs app.py in-process and simulates button clicks / widget changes.
The custom drag-crop canvas is browser-only JavaScript, so these tests inject
the same session state a drag would produce (``pending_box``) and drive the
rest of the flow: crop preview -> CNN prediction -> manual correction ->
explicit "Generate PDF Report" -> separate "Download PDF" -> remove -> start over.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import config
from core import enhancement
from core.model_service import load_model_service

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = str(PROJECT_ROOT / "app.py")
STEPS = [
    "1. Upload a prescription image",
    "2. Manually crop one medicine name",
    "3. Review, correct and manage the medicine list",
    "4. Generate the PDF report",
]


@pytest.fixture(scope="module")
def model_service():
    return load_model_service(config.MODEL_PATH, config.LABELS_PATH)


def _new_app() -> AppTest:
    return AppTest.from_file(APP_FILE, default_timeout=180)


def _assert_no_exceptions(at: AppTest) -> None:
    assert len(at.exception) == 0, [exc.value for exc in at.exception]


def _make_page() -> np.ndarray:
    """A synthetic 360 x 520 'prescription page' with two dark bars."""
    page = np.full((360, 520, 3), 248, dtype=np.uint8)
    page[40:70, 60:220] = 20
    page[120:150, 80:300] = 20
    return page


def _inject_loaded_page(at: AppTest, page: np.ndarray) -> None:
    """Pre-populate session state exactly as a successful upload would."""
    at.session_state["upload_hash"] = "a" * 64
    at.session_state["source_name"] = "synthetic_prescription.png"
    at.session_state["page_original"] = page
    at.session_state["original_png"] = enhancement.encode_png(page)
    at.session_state["original_data_url"] = enhancement.to_data_url(page)


def _button(at: AppTest, key: str):
    return next(button for button in at.button if button.key == key)


def _has_button(at: AppTest, key_prefix: str) -> bool:
    return any(button.key and button.key.startswith(key_prefix) for button in at.button)


def _metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def _download_buttons(at: AppTest):
    return list(at.get("download_button"))


def _generate_button(at: AppTest):
    return next(button for button in at.button if button.key == "generate_pdf")


def _download_report_text(pdf: bytes) -> str:
    """Visible text of a ReportLab PDF (content streams are ASCII85 + Flate)."""
    import base64
    import re
    import zlib

    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        data = match.group(1).rstrip(b"\r\n")
        decoded = None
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


# --------------------------------------------------------------------------- #
# Fresh start + model health warning
# --------------------------------------------------------------------------- #
def test_fresh_app_starts_with_upload_step_and_honest_health_status(model_service) -> None:
    at = _new_app()
    at.run()
    _assert_no_exceptions(at)

    assert at.title[0].value == "🩺 Doctor's Handwritten Prescription Recognition System"
    assert [s.value for s in at.subheader] == [STEPS[0]]

    infos = [info.value for info in at.info]
    assert any("Upload a prescription image above to start" in text for text in infos)

    # Sidebar always describes the model that was actually loaded.
    sidebar_text = " ".join(str(element.value) for element in at.sidebar.markdown)
    assert "prescription_cnn_model.keras" in sidebar_text
    assert "prescription_cnn_labels.json" in sidebar_text
    assert "78" in sidebar_text

    page_errors = [error.value for error in at.error]
    if model_service.health["healthy"]:
        assert not any("Model health warning" in text for text in page_errors)
        assert any("responding" in s.value for s in at.sidebar.success)
    else:
        # The shipped model fails the probe -> the user must be warned on the
        # page, in the sidebar, and again inside the PDF (tested below).
        assert any("Model health warning" in text for text in page_errors)
        assert any("health check failed" in e.value for e in at.sidebar.error)
        assert any("sensitivity" in c.value for c in at.sidebar.caption)


# --------------------------------------------------------------------------- #
# Full flow with a loaded page
# --------------------------------------------------------------------------- #
def test_crop_predict_correct_remove_and_report_flow(model_service) -> None:
    page = _make_page()
    at = _new_app()
    _inject_loaded_page(at, page)
    at.run()
    _assert_no_exceptions(at)

    assert [s.value for s in at.subheader] == STEPS

    # Both original and enhanced views are offered (enhancement is on by default).
    view_radio = next(r for r in at.radio if r.key == "crop_view_choice")
    assert view_radio.options == ["Original image", "Enhanced image (readability only)"]

    # Nothing selected and nothing added yet.
    assert at.session_state["pending_box"] is None
    assert not _has_button(at, "add_crop_")
    assert any("No medicine crops added yet" in i.value for i in at.info)

    # --- Step 2: select the enhanced VIEW, enter a box, predict --------------
    view_radio.set_value("Enhanced image (readability only)").run()
    _assert_no_exceptions(at)

    page_key = "a" * 10
    next(n for n in at.number_input if n.key == f"manual_x1_{page_key}").set_value(60)
    next(n for n in at.number_input if n.key == f"manual_y1_{page_key}").set_value(40)
    next(n for n in at.number_input if n.key == f"manual_x2_{page_key}").set_value(220)
    next(n for n in at.number_input if n.key == f"manual_y2_{page_key}").set_value(70)
    _button(at, f"use_manual_{page_key}").click().run()
    _assert_no_exceptions(at)

    pending = at.session_state["pending_box"]
    assert pending == pytest.approx(
        {"x1": 60 / 520, "y1": 40 / 360, "x2": 220 / 520, "y2": 70 / 360}, abs=1e-4
    )
    assert _has_button(at, "add_crop_")

    _button(at, f"add_crop_{page_key}").click().run()
    _assert_no_exceptions(at)

    items = at.session_state["items"]
    assert len(items) == 1
    item = items[0]
    assert item["id"] == 1
    assert item["box_px"] == (60, 40, 220, 70)

    # The crop was cut from the ORIGINAL page, even though the enhanced view
    # was selected in the crop window.
    saved_crop = cv2.imdecode(np.frombuffer(item["crop_png"], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(saved_crop, page[40:70, 60:220])

    prediction = item["prediction"]
    predicted_label = prediction["label"]
    confidence = prediction["confidence"]
    assert predicted_label in model_service.labels
    assert 0.0 <= confidence <= 100.0
    assert len(prediction["top_k"]) == 3
    assert prediction["top_k"][0] == {"label": predicted_label, "confidence": confidence}

    # The selection is consumed, so the same box is not added twice by accident.
    assert at.session_state["pending_box"] is None
    assert not _has_button(at, "add_crop_")

    # --- Step 3: review card shows prediction + confidence -------------------
    select_box = next(s for s in at.selectbox if s.key == "item_select_1")
    assert select_box.value == predicted_label
    assert len(select_box.options) == 78
    custom_box = next(t for t in at.text_input if t.key == "item_custom_1")
    assert custom_box.value == ""

    assert any(
        f"Final name: {predicted_label} - unchanged (CNN prediction confirmed)" in s.value
        for s in at.success
    )

    # --- Step 4: report metrics + explicit preparation button ----------------
    low = 1 if confidence < config.CONFIDENCE_LOW else 0
    assert _metrics(at) == {
        "Medicine entries": "1",
        "Manually corrected": "0",
        "Mean CNN confidence": f"{confidence:.2f}%",
        "Low-confidence entries": str(low),
    }
    # Predicting only runs the CNN and adds to the list: the report is NOT
    # built and NO download button exists until the user asks for a report.
    assert at.session_state["pdf_bytes"] is None
    assert at.session_state["pdf_signature"] is None
    assert _download_buttons(at) == []
    assert _generate_button(at).label == "Generate PDF Report"
    assert any(
        "Click 'Generate PDF Report' to prepare the file" in c.value for c in at.caption
    )

    # --- Manual correction with the dropdown ---------------------------------
    replacement = "Napa" if predicted_label != "Napa" else "Ace"
    next(s for s in at.selectbox if s.key == "item_select_1").select(replacement).run()
    _assert_no_exceptions(at)

    assert any(
        f"Final name: {replacement} - manually corrected "
        f"(CNN had predicted {predicted_label})" in w.value
        for w in at.warning
    )
    assert _metrics(at)["Manually corrected"] == "1"
    assert _metrics(at)["Medicine entries"] == "1"

    # --- Manual correction by typing a custom name (overrides dropdown) ------
    next(t for t in at.text_input if t.key == "item_custom_1").set_value(
        "  Custom Name  "
    ).run()
    _assert_no_exceptions(at)
    assert any(
        "Final name: Custom Name - manually corrected" in w.value for w in at.warning
    )
    assert _metrics(at)["Manually corrected"] == "1"

    # Clearing the custom text falls back to the dropdown choice.
    next(t for t in at.text_input if t.key == "item_custom_1").set_value("").run()
    _assert_no_exceptions(at)
    assert any(f"Final name: {replacement} - manually corrected" in w.value for w in at.warning)

    # --- Remove the item ------------------------------------------------------
    _button(at, "remove_1").click().run()
    _assert_no_exceptions(at)
    assert at.session_state["items"] == []
    assert any("No medicine crops added yet" in i.value for i in at.info)
    assert _metrics(at) == {}
    assert _download_buttons(at) == []
    assert at.session_state["pdf_bytes"] is None
    assert not _has_button(at, "generate_pdf")


# --------------------------------------------------------------------------- #
# PDF preparation / download gating
# --------------------------------------------------------------------------- #
def _app_with_one_prediction() -> AppTest:
    """Run the app up to one predicted medicine (no PDF prepared)."""
    at = _new_app()
    _inject_loaded_page(at, _make_page())
    at.session_state["pending_box"] = {"x1": 0.10, "y1": 0.10, "x2": 0.44, "y2": 0.21}
    at.run()
    _assert_no_exceptions(at)
    page_key = "a" * 10
    _button(at, f"add_crop_{page_key}").click().run()
    _assert_no_exceptions(at)
    assert len(at.session_state["items"]) == 1
    return at


def test_predicting_does_not_generate_or_download_a_pdf(model_service) -> None:
    at = _new_app()
    _inject_loaded_page(at, _make_page())
    at.session_state["pending_box"] = {"x1": 0.10, "y1": 0.10, "x2": 0.44, "y2": 0.21}
    at.run()
    _assert_no_exceptions(at)

    # Before predicting: nothing prepared, no PDF button of any kind.
    assert at.session_state["pdf_bytes"] is None
    assert _download_buttons(at) == []

    _button(at, "add_crop_" + "a" * 10).click().run()
    _assert_no_exceptions(at)

    # Predicting ran the CNN and added the item...
    assert len(at.session_state["items"]) == 1
    assert any("CNN prediction:" in m.value for m in at.markdown)
    # ...but it did NOT build a PDF and did NOT offer a download.
    assert at.session_state["pdf_bytes"] is None
    assert at.session_state["pdf_signature"] is None
    assert _download_buttons(at) == []
    assert not any("PDF report ready" in s.value for s in at.success)

    # Predicting a second crop also leaves the report untouched.
    at.session_state["pending_box"] = {"x1": 0.18, "y1": 0.36, "x2": 0.58, "y2": 0.44}
    at.run()
    _assert_no_exceptions(at)
    _button(at, "add_crop_" + "a" * 10).click().run()
    _assert_no_exceptions(at)
    assert len(at.session_state["items"]) == 2
    assert at.session_state["pdf_bytes"] is None
    assert _download_buttons(at) == []


def test_pdf_preparation_requires_explicit_click_then_download_is_separate(model_service) -> None:
    at = _app_with_one_prediction()

    # The explicit preparation button exists, no download yet.
    assert _generate_button(at).label == "Generate PDF Report"
    assert _download_buttons(at) == []

    # Changing a widget that is NOT the preparation button must not build a PDF.
    next(t for t in at.text_area if t.key == "report_notes").set_value("Checked by eye.").run()
    _assert_no_exceptions(at)
    assert at.session_state["pdf_bytes"] is None
    assert _download_buttons(at) == []

    # Explicit click on "Generate PDF Report" prepares the PDF only.
    _generate_button(at).click().run()
    _assert_no_exceptions(at)
    pdf_bytes = at.session_state["pdf_bytes"]
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes[:5] == b"%PDF-"
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    assert len(pdf_bytes) > 5000
    assert any("PDF report ready" in s.value for s in at.success)

    # The separate "Download PDF" button now exists and ignores the rerun.
    downloads = _download_buttons(at)
    assert len(downloads) == 1
    assert downloads[0].label == "Download PDF"
    assert downloads[0].key == "download_pdf"
    assert downloads[0].proto.ignore_rerun is True
    assert downloads[0].proto.url.endswith(".pdf")

    # Download is a separate explicit click: it serves the already prepared
    # bytes and does not trigger another preparation.
    downloads[0].click().run()
    _assert_no_exceptions(at)
    assert at.session_state["pdf_bytes"] is pdf_bytes
    assert len(_download_buttons(at)) == 1


def test_prepared_pdf_regenerates_when_name_or_notes_change(model_service) -> None:
    at = _app_with_one_prediction()
    _generate_button(at).click().run()
    _assert_no_exceptions(at)

    first_bytes = at.session_state["pdf_bytes"]
    first_sig = at.session_state["pdf_signature"]
    assert first_sig is not None

    # Changing a medicine name (dropdown) changes the fingerprint -> the
    # prepared report is rebuilt so the download matches the screen.
    predicted_label = at.session_state["items"][0]["prediction"]["label"]
    replacement = "Napa" if predicted_label != "Napa" else "Ace"
    next(s for s in at.selectbox if s.key == "item_select_1").select(replacement).run()
    _assert_no_exceptions(at)
    second_bytes = at.session_state["pdf_bytes"]
    second_sig = at.session_state["pdf_signature"]
    assert second_bytes is not None and second_bytes != first_bytes
    assert second_sig != first_sig
    assert len(_download_buttons(at)) == 1
    assert _download_report_text(second_bytes).count(replacement) >= 1

    # Changing the reviewer notes changes the fingerprint -> rebuilt again.
    next(t for t in at.text_area if t.key == "report_notes").set_value(
        "Notes added after the first generation."
    ).run()
    _assert_no_exceptions(at)
    third_bytes = at.session_state["pdf_bytes"]
    assert third_bytes is not None and third_bytes != second_bytes
    assert at.session_state["pdf_signature"] != second_sig
    assert "Notes added after the first generation." in _download_report_text(third_bytes)
    assert len(_download_buttons(at)) == 1


def test_prepared_pdf_is_dropped_when_the_medicine_list_changes(model_service) -> None:
    at = _app_with_one_prediction()
    _generate_button(at).click().run()
    _assert_no_exceptions(at)
    assert at.session_state["pdf_bytes"] is not None
    assert len(_download_buttons(at)) == 1

    # Removing the item leaves nothing to report: the prepared PDF and the
    # download button are gone (no stale download for a changed list).
    _button(at, "remove_1").click().run()
    _assert_no_exceptions(at)
    assert at.session_state["items"] == []
    assert at.session_state["pdf_bytes"] is None
    assert at.session_state["pdf_signature"] is None
    assert _download_buttons(at) == []


def test_start_over_forgets_a_prepared_pdf(model_service) -> None:
    at = _app_with_one_prediction()
    _generate_button(at).click().run()
    _assert_no_exceptions(at)
    assert at.session_state["pdf_bytes"] is not None

    next(b for b in at.button if b.label == "Start over (clear image + list)").click().run()
    _assert_no_exceptions(at)
    assert at.session_state["pdf_bytes"] is None
    assert at.session_state["pdf_signature"] is None
    assert _download_buttons(at) == []
    assert not _has_button(at, "generate_pdf")


# --------------------------------------------------------------------------- #
# Smaller behaviours
# --------------------------------------------------------------------------- #
def test_too_small_box_shows_a_warning_and_no_add_button() -> None:
    at = _new_app()
    _inject_loaded_page(at, _make_page())
    at.session_state["pending_box"] = {"x1": 0.10, "y1": 0.10, "x2": 0.1005, "y2": 0.1005}
    at.run()
    _assert_no_exceptions(at)

    assert any("too small" in w.value for w in at.warning)
    assert not _has_button(at, "add_crop_")


def test_turning_enhancement_off_removes_the_enhanced_view() -> None:
    at = _new_app()
    _inject_loaded_page(at, _make_page())
    at.run()
    _assert_no_exceptions(at)

    checkbox = next(c for c in at.checkbox if c.key == "enhance_enabled")
    assert checkbox.value is True
    checkbox.uncheck().run()
    _assert_no_exceptions(at)

    assert at.session_state["enhance_enabled"] is False
    view_radio = next(r for r in at.radio if r.key == "crop_view_choice")
    assert view_radio.options == ["Original image"]
    assert all(slider.disabled for slider in at.slider)


def test_start_over_clears_the_page_and_medicine_list() -> None:
    at = _new_app()
    _inject_loaded_page(at, _make_page())
    at.session_state["pending_box"] = {"x1": 0.10, "y1": 0.10, "x2": 0.44, "y2": 0.21}
    at.run()
    _assert_no_exceptions(at)
    assert at.session_state["page_original"] is not None
    assert at.session_state["pending_box"] is not None

    next(b for b in at.button if b.label == "Start over (clear image + list)").click().run()
    _assert_no_exceptions(at)

    assert at.session_state["page_original"] is None
    assert at.session_state["original_png"] is None
    assert at.session_state["pending_box"] is None
    assert at.session_state["items"] == []
    assert at.session_state["upload_hash"] is None
    assert any("Upload a prescription image above to start" in i.value for i in at.info)


def test_page_error_from_a_bad_upload_is_shown() -> None:
    at = _new_app()
    at.session_state["page_error"] = f"The image is too large. Maximum size is {config.MAX_UPLOAD_MB} MB."
    at.run()
    _assert_no_exceptions(at)
    assert any("too large" in e.value for e in at.error)
    assert any("Upload a prescription image above to start" in i.value for i in at.info)
