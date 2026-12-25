"""Doctor's Handwritten Prescription Recognition System - Streamlit app.

Run from the project folder:
    streamlit run app.py

Flow:
    1. Upload a prescription photo (kept in memory, never written to disk).
    2. Optionally view an OpenCV-enhanced copy (denoise + CLAHE, readability only).
    3. Manually drag a box around ONE medicine name -> crop is cut from the
       ORIGINAL image -> CNN predicts the medicine + confidence + top-3.
    4. Review each entry, correct it manually if needed, remove mistakes.
    5. Click "Generate PDF Report" to build the report in memory, then click
       the separate "Download PDF" button to save it. Predicting a medicine
       never builds or downloads a PDF.

The CNN is only used for prediction. The .keras file is never modified.
"""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

import config
from core import enhancement, report, review
from core.crop_widget import render_crop_canvas
from core.cropping import crop_from_normalized, pixels_to_normalized
from core.model_service import ModelError, load_model_service

st.set_page_config(
    page_title="Prescription Recognition",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
DEFAULT_STATE: dict[str, Any] = {
    "upload_hash": None,
    "uploader_version": 0,
    "source_name": "",
    "page_error": None,
    "page_original": None,       # working copy as an OpenCV BGR array
    "original_png": None,
    "original_data_url": None,
    "page_enhanced": None,       # OpenCV grayscale enhanced image
    "enhanced_png": None,
    "enhanced_data_url": None,
    "enhanced_key": None,        # (upload hash, clip, denoise) of page_enhanced
    "enhance_enabled": True,
    "enhance_clip": float(config.CLAHE_CLIP_LIMIT),
    "enhance_denoise": float(config.DENOISE_STRENGTH),
    "pending_box": None,         # normalised drag box waiting to be added
    "seen_box_nonce": None,      # last drag event already handled
    "crop_view_choice": "Original image",
    "items": [],                 # medicine list: crops + CNN predictions
    "next_item_id": 1,
    "report_notes": "",
    "pdf_bytes": None,           # prepared report; stays None until the user asks for it
    "pdf_signature": None,       # fingerprint of the content the report was built from
    "pdf_items_fp": None,        # fingerprint of the medicine list when it was built
}


def init_state() -> None:
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_page_state() -> None:
    """Forget the current prescription, its boxes and its medicine list."""
    for key in (
        "page_original", "original_png", "original_data_url",
        "page_enhanced", "enhanced_png", "enhanced_data_url", "enhanced_key",
        "pending_box", "seen_box_nonce", "pdf_bytes", "pdf_signature", "pdf_items_fp",
    ):
        st.session_state[key] = None
    st.session_state.pop("report_notes", None)  # let the notes box start empty again
    st.session_state["source_name"] = ""
    st.session_state["items"] = []
    st.session_state["crop_view_choice"] = "Original image"


def start_over() -> None:
    """Sidebar button: clear everything and show an empty uploader again."""
    reset_page_state()
    st.session_state["upload_hash"] = None
    st.session_state["page_error"] = None
    st.session_state["uploader_version"] = int(st.session_state["uploader_version"]) + 1


@st.cache_resource(show_spinner=False)
def get_model_service():
    """Load the CNN + labels once per server process (read-only use)."""
    return load_model_service(config.MODEL_PATH, config.LABELS_PATH)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def load_upload(raw: bytes, name: str, digest: str) -> None:
    """Validate and store a newly uploaded prescription image."""
    reset_page_state()
    st.session_state["upload_hash"] = digest
    st.session_state["source_name"] = name

    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        st.session_state["page_error"] = (
            f"The image is too large. Maximum size is {config.MAX_UPLOAD_MB} MB."
        )
        return
    try:
        page = enhancement.decode_image(raw)
    except enhancement.ImageError as exc:
        st.session_state["page_error"] = str(exc)
        return

    # Work on a scaled copy so large phone photos stay fast. The uploaded
    # bytes are only kept in memory and are never modified or saved.
    page = enhancement.limit_working_size(page)
    st.session_state["page_original"] = page
    st.session_state["original_png"] = enhancement.encode_png(page)
    st.session_state["original_data_url"] = enhancement.to_data_url(page, quality=90)


def get_enhanced(page, digest: str | None, clip: float, denoise: float):
    """Return the OpenCV-enhanced image, recomputing only when settings change."""
    key = (digest, round(float(clip), 2), round(float(denoise), 1))
    if st.session_state.get("enhanced_key") != key or st.session_state.get("page_enhanced") is None:
        with st.spinner("Enhancing the image with OpenCV (denoise + CLAHE)..."):
            enhanced = enhancement.enhance_image(
                page,
                clip_limit=clip,
                tile_grid=config.CLAHE_TILE_GRID,
                denoise_strength=denoise,
            )
            st.session_state["page_enhanced"] = enhanced
            st.session_state["enhanced_png"] = enhancement.encode_png(enhanced)
            st.session_state["enhanced_data_url"] = enhancement.to_data_url(enhanced, quality=90)
            st.session_state["enhanced_key"] = key
    return st.session_state["page_enhanced"]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(service) -> None:
    with st.sidebar:
        st.header("Model")
        health = service.health or {}
        healthy = bool(health.get("healthy", False))
        if healthy:
            st.success("Model loaded and responding to different test images.")
        else:
            st.error("Model health check failed. Predictions are unreliable - see the banner on the page.")

        st.markdown(
            f"- **Model file:** `{service.model_path.name}`\n"
            + (
                f"- **Ensemble model:** `{service.ensemble_model_path.name}`\n"
                if service.ensemble_active
                else ""
            )
            + f"- **Labels file:** `{service.labels_path.name}`\n"
            f"- **Medicine classes:** {service.num_classes}\n"
            f"- **Input:** {service.input_size[0]} x {service.input_size[1]} grayscale\n"
            f"- **Inference:** {len(config.TTA_VIEWS) if config.TTA_ENABLED else 1} TTA views, "
            f"{'2-model ensemble' if service.ensemble_active else 'single model'}\n"
            f"- **File size:** {service.model_path.stat().st_size / 1024:,.0f} KB (read-only)"
        )
        if health and not healthy:
            st.caption(
                f"Health probe: input sensitivity {health['sensitivity']:.4f} "
                f"(needs >= 0.01), peak confidence {health['peak_confidence'] * 100:.1f}% "
                f"(needs >= 20%)."
            )

        st.divider()
        st.header("OpenCV enhancement")
        enhance_on = st.checkbox(
            "Enhance image for readability",
            key="enhance_enabled",
            help="Grayscale -> denoise -> CLAHE. Only noise and contrast change; "
                 "strokes are never redrawn, thinned or binarised.",
        )
        st.slider(
            "CLAHE clip limit",
            min_value=1.0,
            max_value=4.0,
            step=0.1,
            key="enhance_clip",
            disabled=not enhance_on,
            help="Higher values give stronger local contrast.",
        )
        st.slider(
            "Denoise strength (h)",
            min_value=3.0,
            max_value=20.0,
            step=1.0,
            key="enhance_denoise",
            disabled=not enhance_on,
            help="Higher values remove more grain but can soften faint strokes.",
        )

        st.divider()
        if st.button("Start over (clear image + list)", width="stretch"):
            start_over()
            st.rerun()

        st.divider()
        st.info(config.DISCLAIMER)


# --------------------------------------------------------------------------- #
# Step 1 + 2: upload, preview, crop
# --------------------------------------------------------------------------- #
def render_upload_preview(page, enhanced) -> None:
    """Show the original and (when enabled) the OpenCV-enhanced image."""
    height, width = page.shape[:2]
    if enhanced is not None:
        left, right = st.columns(2)
        with left:
            st.image(
                enhancement.to_rgb(page),
                caption=f"Original ({width} x {height} px) - the CNN is fed crops from this image",
                width="stretch",
            )
        with right:
            st.image(
                enhanced,
                caption="OpenCV enhanced (denoise + CLAHE) - for readability only",
                width="stretch",
                clamp=True,
            )
    else:
        st.image(
            enhancement.to_rgb(page),
            caption=f"Original ({width} x {height} px) - enhancement is turned off",
            width="stretch",
        )


def render_crop_step(service, page, enhanced) -> None:
    st.subheader("2. Manually crop one medicine name")

    options = ["Original image"]
    if enhanced is not None:
        options.append("Enhanced image (readability only)")
    if st.session_state.get("crop_view_choice") not in options:
        st.session_state["crop_view_choice"] = options[0]

    view_choice = st.radio(
        "Image shown in the crop window",
        options=options,
        horizontal=True,
        key="crop_view_choice",
        help="The box you draw is always cut from the ORIGINAL image, so enhancement "
             "never changes the pixels the CNN receives.",
    )
    use_enhanced_view = view_choice.startswith("Enhanced")
    crop_view_url = (
        st.session_state["enhanced_data_url"] if use_enhanced_view else st.session_state["original_data_url"]
    )

    page_key = str(st.session_state.get("upload_hash") or "page")[:10]
    component_key = f"crop_canvas_{page_key}"

    box_value = render_crop_canvas(
        key=component_key,
        image_data_url=crop_view_url,
        box=st.session_state["pending_box"],
        max_height=520,
    )

    # A new drag (or "Clear selection") arrives as a dict with a fresh nonce.
    if isinstance(box_value, dict):
        nonce = box_value.get("nonce")
        if nonce is not None and nonce != st.session_state.get("seen_box_nonce"):
            st.session_state["seen_box_nonce"] = nonce
            if box_value.get("cleared"):
                st.session_state["pending_box"] = None
            else:
                try:
                    st.session_state["pending_box"] = {
                        "x1": float(box_value["x1"]),
                        "y1": float(box_value["y1"]),
                        "x2": float(box_value["x2"]),
                        "y2": float(box_value["y2"]),
                    }
                except (KeyError, TypeError, ValueError):
                    st.session_state["pending_box"] = None
            # Rerun once so the crop canvas is redrawn from the confirmed box
            # (otherwise the canvas could keep showing the previous selection).
            st.rerun()

    # Fallback for touch screens / keyboard users: type pixel coordinates.
    with st.expander("Crop without dragging (enter pixel coordinates)"):
        page_h, page_w = page.shape[:2]
        col_l, col_t, col_r, col_b = st.columns(4)
        left = col_l.number_input(
            "Left (x1)", min_value=0, max_value=max(0, page_w - 1),
            value=int(page_w * 0.25), step=5, key=f"manual_x1_{page_key}",
        )
        top = col_t.number_input(
            "Top (y1)", min_value=0, max_value=max(0, page_h - 1),
            value=int(page_h * 0.25), step=5, key=f"manual_y1_{page_key}",
        )
        right = col_r.number_input(
            "Right (x2)", min_value=1, max_value=page_w,
            value=int(page_w * 0.75), step=5, key=f"manual_x2_{page_key}",
        )
        bottom = col_b.number_input(
            "Bottom (y2)", min_value=1, max_value=page_h,
            value=int(page_h * 0.45), step=5, key=f"manual_y2_{page_key}",
        )
        if st.button("Use these coordinates", key=f"use_manual_{page_key}"):
            if int(right) > int(left) and int(bottom) > int(top):
                st.session_state["pending_box"] = pixels_to_normalized(
                    (int(left), int(top), int(right), int(bottom)), page_w, page_h
                )
                st.rerun()
            else:
                st.warning("Right must be greater than Left, and Bottom must be greater than Top.")

    # Preview the pending crop and let the user run the CNN on it.
    pending_box = st.session_state["pending_box"]
    if pending_box is None:
        st.caption(
            "No area selected yet. Drag a rectangle on the crop window above, "
            "then click 'Predict & add to medicine list'."
        )
        return

    try:
        crop, box_px = crop_from_normalized(page, pending_box)
    except ValueError as exc:
        st.warning(str(exc))
        return

    st.markdown("**Selected crop** (cut from the original image):")
    col_crop, col_info = st.columns([1, 3])
    crop_w, crop_h = box_px[2] - box_px[0], box_px[3] - box_px[1]
    with col_crop:
        st.image(enhancement.to_rgb(crop), caption=f"{crop_w} x {crop_h} px", width=220)
    with col_info:
        st.write(
            f"Box on the original image: left **{box_px[0]} px**, top **{box_px[1]} px**, "
            f"right **{box_px[2]} px**, bottom **{box_px[3]} px** "
            f"(original size {page.shape[1]} x {page.shape[0]} px)."
        )
        if st.button("🔍 Predict & add to medicine list", type="primary", key=f"add_crop_{page_key}"):
            try:
                with st.spinner("Running the CNN on this crop..."):
                    prediction = service.predict(crop)
            except Exception as exc:  # shown to the user, app keeps running
                st.error(f"The prediction failed: {exc}")
            else:
                st.session_state["items"].append(
                    review.make_item(
                        item_id=st.session_state["next_item_id"],
                        box_px=box_px,
                        crop_png=enhancement.encode_png(crop),
                        prediction=prediction,
                    )
                )
                st.session_state["next_item_id"] += 1
                st.session_state["pending_box"] = None
                st.rerun()
        st.caption("Tip: draw a new box to replace this selection.")


# --------------------------------------------------------------------------- #
# Step 3: review & correct
# --------------------------------------------------------------------------- #
def render_item(service, item: dict[str, Any], index: int) -> None:
    item_id = item["id"]
    prediction = item["prediction"]
    select_key = f"item_select_{item_id}"
    custom_key = f"item_custom_{item_id}"
    if select_key not in st.session_state:
        st.session_state[select_key] = prediction["label"]

    band = review.confidence_band(prediction["confidence"])
    band_text = {
        "low": "Low confidence - check this name carefully by eye",
        "medium": "Medium confidence - double-check by eye",
        "high": "High confidence - still verify against the prescription",
    }[band]

    with st.container(border=True):
        col_crop, col_main, col_side = st.columns([1.1, 2.7, 0.9])

        with col_crop:
            box = item["box_px"]
            st.image(
                item["crop_png"],
                caption=f"Crop #{index + 1} ({box[2] - box[0]} x {box[3] - box[1]} px)",
                width=180,
            )

        with col_main:
            st.markdown(
                f"**CNN prediction:** {prediction['label']} "
                f"({prediction['confidence']:.2f}% confidence)"
            )
            st.progress(
                min(1.0, max(0.0, prediction["confidence"] / 100.0)),
                text=band_text,
            )
            if prediction["top_k"]:
                top3 = "  ·  ".join(
                    f"{rank}) {entry['label']} - {entry['confidence']:.2f}%"
                    for rank, entry in enumerate(prediction["top_k"], start=1)
                )
                st.caption(f"CNN top-3: {top3}")

            st.selectbox(
                "Corrected / confirmed medicine name",
                options=service.labels,
                key=select_key,
                help="Pick the correct name from the 78 medicine classes the CNN was trained on.",
            )
            st.text_input(
                "Or type a different name (optional)",
                key=custom_key,
                placeholder="Leave empty to use the dropdown name above",
                help="If filled in, this text becomes the final name for the report.",
            )

            selected = st.session_state[select_key]
            custom = st.session_state.get(custom_key, "")
            final_label = review.effective_label(selected, custom)
            if final_label == prediction["label"]:
                st.success(f"Final name: {final_label} - unchanged (CNN prediction confirmed)")
            else:
                st.warning(
                    f"Final name: {final_label} - manually corrected "
                    f"(CNN had predicted {prediction['label']})"
                )

        with col_side:
            if st.button("Remove", key=f"remove_{item_id}", width="stretch"):
                st.session_state["items"] = [
                    entry for entry in st.session_state["items"] if entry["id"] != item_id
                ]
                st.rerun()


def collect_reviewed_items(service, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read the current widget values and build the list used for the PDF."""
    reviewed: list[dict[str, Any]] = []
    for item in items:
        predicted = item["prediction"]["label"]
        selected = st.session_state.get(f"item_select_{item['id']}", predicted)
        if selected not in service.labels:
            selected = predicted
        custom = st.session_state.get(f"item_custom_{item['id']}", "")
        reviewed.append(review.report_item(item, selected, custom))
    return reviewed


def render_review_step(service) -> list[dict[str, Any]]:
    st.subheader("3. Review, correct and manage the medicine list")
    items = st.session_state["items"]
    if not items:
        st.info(
            "No medicine crops added yet. Draw a box in step 2 and click "
            "'Predict & add to medicine list'."
        )
        return []

    st.caption(
        "Check every crop against the prescription. When the CNN is wrong, pick the right "
        "name in the dropdown or type it in. Items stay only in this browser session."
    )
    for index, item in enumerate(list(items)):
        render_item(service, item, index)
    return collect_reviewed_items(service, items)


# --------------------------------------------------------------------------- #
# Step 4: PDF report
# --------------------------------------------------------------------------- #
def report_inputs(
    service, reviewed: list[dict[str, Any]], health_warning: str | None
) -> dict[str, Any]:
    """Every input that goes into the PDF report, read from the current state."""
    enhanced_png = (
        st.session_state.get("enhanced_png")
        if bool(st.session_state.get("enhance_enabled"))
        else None
    )
    return {
        "items": reviewed,
        "source_filename": st.session_state.get("source_name", ""),
        "page_image_png": st.session_state.get("original_png"),
        "enhanced_image_png": enhanced_png,
        "model_name": str(getattr(service.model, "name", "CNN")),
        "model_filename": (
            f"{service.model_path.name} + {service.ensemble_model_path.name} (2-model TTA ensemble)"
            if service.ensemble_active
            else service.model_path.name
        ),
        "num_classes": service.num_classes,
        "notes": st.session_state.get("report_notes", "") or "",
        "model_warning": health_warning,
    }


def build_pdf(inputs: dict[str, Any]) -> bytes:
    """Build the report from ``report_inputs`` (ReportLab, in memory only)."""
    return report.build_report_pdf(
        inputs["items"],
        source_filename=inputs["source_filename"],
        page_image_png=inputs["page_image_png"],
        enhanced_image_png=inputs["enhanced_image_png"],
        model_name=inputs["model_name"],
        model_filename=inputs["model_filename"],
        num_classes=inputs["num_classes"],
        notes=inputs["notes"],
        model_warning=inputs["model_warning"],
    )


def report_fingerprint(inputs: dict[str, Any]) -> str:
    """Fingerprint of the report content; changes when names or notes change."""
    return review.report_fingerprint(
        inputs["items"],
        source_filename=inputs["source_filename"],
        page_image_png=inputs["page_image_png"],
        enhanced_image_png=inputs["enhanced_image_png"],
        model_name=inputs["model_name"],
        model_filename=inputs["model_filename"],
        num_classes=inputs["num_classes"],
        notes=inputs["notes"],
        model_warning=inputs["model_warning"],
    )


def clear_prepared_pdf() -> None:
    """Forget a prepared report (it no longer matches the current session)."""
    st.session_state["pdf_bytes"] = None
    st.session_state["pdf_signature"] = None
    st.session_state["pdf_items_fp"] = None


def render_report_step(service, reviewed: list[dict[str, Any]], health_warning: str | None) -> None:
    st.subheader("4. Generate the PDF report")
    if not reviewed:
        clear_prepared_pdf()
        st.caption("Add at least one medicine crop above to generate a report.")
        return

    stats = review.summarize(reviewed)
    col_1, col_2, col_3, col_4 = st.columns(4)
    col_1.metric("Medicine entries", stats["total"])
    col_2.metric("Manually corrected", stats["corrected"])
    col_3.metric("Mean CNN confidence", f"{stats['average_confidence']:.2f}%")
    col_4.metric("Low-confidence entries", stats["low_confidence"])

    st.text_area(
        "Reviewer notes for the report (optional)",
        key="report_notes",
        height=90,
        placeholder="Example: Names checked against the original prescription by ...",
    )

    inputs = report_inputs(service, reviewed, health_warning)
    signature = report_fingerprint(inputs)
    items_fp = review.items_fingerprint(st.session_state["items"])

    # A report prepared for a different medicine list (an item was added or
    # removed) no longer describes what is on screen: drop it. Nothing is
    # rebuilt here - the user has to ask for a new report explicitly.
    prepared = st.session_state.get("pdf_bytes") is not None
    if prepared and st.session_state.get("pdf_items_fp") != items_fp:
        clear_prepared_pdf()
        prepared = False

    # --- Preparation: only this explicit click builds the PDF. -------------
    generate_clicked = st.button(
        "Generate PDF Report",
        key="generate_pdf",
        icon=":material/picture_as_pdf:",
        help="Builds the PDF report in memory from the medicine list, the final "
             "names and the reviewer notes above. Predicting a medicine never "
             "builds or downloads a report.",
    )
    if generate_clicked:
        try:
            with st.spinner("Generating the PDF report..."):
                pdf_bytes = build_pdf(inputs)
        except Exception as exc:  # keep the app usable if ReportLab fails
            clear_prepared_pdf()
            st.error(f"The PDF report could not be built: {exc}")
        else:
            st.session_state["pdf_bytes"] = pdf_bytes
            st.session_state["pdf_signature"] = signature
            st.session_state["pdf_items_fp"] = items_fp
            prepared = True

    if not prepared:
        if not generate_clicked:  # a failed build already showed its error
            st.caption(
                "Click 'Generate PDF Report' to prepare the file. "
                "Nothing is built or downloaded before that."
            )
        return

    # --- Keep a prepared report current -------------------------------------
    # Changing a medicine name, the reviewer notes, or the enhanced image
    # changed the fingerprint: rebuild so the offered download matches the
    # screen. This only happens after a report was explicitly prepared.
    if st.session_state.get("pdf_signature") != signature:
        try:
            with st.spinner("Updating the PDF report with your changes..."):
                st.session_state["pdf_bytes"] = build_pdf(inputs)
        except Exception as exc:
            clear_prepared_pdf()
            st.error(f"The PDF report could not be rebuilt: {exc}")
            return
        st.session_state["pdf_signature"] = signature

    st.success("PDF report ready. Click 'Download PDF' to save it.")
    # on_click="ignore": the download saves the prepared bytes without
    # rerunning the app, so the file always matches the prepared report.
    st.download_button(
        "Download PDF",
        data=st.session_state["pdf_bytes"],
        file_name=f"prescription_report_{st.session_state.get('upload_hash', 'page')[:8]}.pdf",
        mime="application/pdf",
        key="download_pdf",
        on_click="ignore",
        type="primary",
        icon=":material/download:",
        help="Saves the PDF report you generated above: the prescription image, each crop, "
             "CNN predictions, confidence scores, your corrections and notes.",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()

    st.title("🩺 Doctor's Handwritten Prescription Recognition System")
    st.caption(
        "Upload a prescription photo → optionally view an OpenCV-enhanced copy → drag a box "
        "around each medicine name → CNN predicts the name and confidence → correct it if "
        "needed → download a PDF report."
    )

    try:
        with st.spinner("Loading the CNN model and medicine labels..."):
            service = get_model_service()
    except Exception as exc:  # ModelError carries a friendly message
        st.error(f"The model could not be loaded: {exc}")
        st.info(
            f"Expected model: `{config.MODEL_PATH.name}` and labels: "
            f"`{config.LABELS_PATH.name}`. Check both files and reload the page."
        )
        return

    health_warning = service.health_warning()
    render_sidebar(service)

    if health_warning:
        st.error("**Model health warning.** " + health_warning)

    st.subheader("1. Upload a prescription image")
    upload = st.file_uploader(
        "Choose a prescription photo (PNG, JPG, WEBP or BMP)",
        type=config.ALLOWED_UPLOAD_TYPES,
        key=f"uploader_{st.session_state['uploader_version']}",
        help=f"Maximum {config.MAX_UPLOAD_MB} MB. Large photos are scaled down to "
             f"{config.MAX_WORKING_SIDE} px on the longest side for speed.",
    )

    if upload is not None:
        raw = upload.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != st.session_state.get("upload_hash"):
            load_upload(raw, upload.name, digest)

    if st.session_state.get("page_error"):
        st.error(st.session_state["page_error"])

    page = st.session_state.get("page_original")
    if page is None:
        st.info("Upload a prescription image above to start. Steps 2-4 will appear here.")
        st.divider()
        st.caption(config.DISCLAIMER)
        return

    # OpenCV enhancement (recomputed only when the image or sliders change).
    enhanced = None
    if st.session_state.get("enhance_enabled"):
        enhanced = get_enhanced(
            page,
            st.session_state.get("upload_hash"),
            float(st.session_state.get("enhance_clip", config.CLAHE_CLIP_LIMIT)),
            float(st.session_state.get("enhance_denoise", config.DENOISE_STRENGTH)),
        )

    st.caption(
        f"Loaded **{st.session_state.get('source_name') or 'prescription'}** "
        f"({page.shape[1]} x {page.shape[0]} px working copy)."
    )
    render_upload_preview(page, enhanced)
    st.divider()

    render_crop_step(service, page, enhanced)
    st.divider()

    reviewed = render_review_step(service)
    st.divider()

    render_report_step(service, reviewed, health_warning)
    st.divider()
    st.caption(config.DISCLAIMER)


if __name__ == "__main__":
    main()
