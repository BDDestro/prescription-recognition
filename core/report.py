"""Build the downloadable PDF report with ReportLab.

The report contains ONLY what the user and the CNN produced:
  * prescription image (original, and enhanced when available),
  * each manually cropped medicine name with its crop image,
  * the CNN prediction, confidence and top-3 alternatives,
  * the reviewer's final (possibly corrected) name and whether it was corrected,
  * optional reviewer notes.

It never adds dosage, frequency, duration or invented medicine names.
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config
from core.review import confidence_band, summarize

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 16 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

NAVY = colors.HexColor("#1f3a5f")
TEAL = colors.HexColor("#0f766e")
AMBER = colors.HexColor("#b45309")
RED = colors.HexColor("#b91c1c")
DARK_RED = colors.HexColor("#991b1b")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#475569")
BORDER = colors.HexColor("#cbd5e1")
LIGHT = colors.HexColor("#f8fafc")
HEAD_BG = colors.HexColor("#e2e8f0")
NOTE_BG = colors.HexColor("#fff7e6")
NOTE_BORDER = colors.HexColor("#d9a400")
WARN_BG = colors.HexColor("#fef2f2")
WARN_BORDER = colors.HexColor("#fca5a5")

DISCLAIMER_TEXT = (
    "Academic demonstration only. The medicine names below were predicted by a CNN "
    "trained on a small set of handwritten words and may be wrong. Every name must be "
    "checked against the original prescription by a qualified person. This report "
    "contains no dosage, frequency, duration or treatment advice."
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _safe(text: Any) -> str:
    """Make text safe for the built-in PDF fonts (Latin-1) and for Paragraph XML."""
    raw = "" if text is None else str(text)
    latin = raw.encode("latin-1", "replace").decode("latin-1")
    return escape(latin)


def _paragraph(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_safe(text), style)


def _rich(markup: str, style: ParagraphStyle) -> Paragraph:
    """Paragraph from trusted markup whose dynamic parts were escaped with _safe()."""
    return Paragraph(markup, style)


def _make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=18, leading=22, textColor=NAVY, spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.8, leading=12, textColor=MUTED, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "ReportH2", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=12, leading=15, textColor=NAVY, spaceBefore=8, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "ReportBody", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.2, leading=12.6, textColor=INK,
        ),
        "small": ParagraphStyle(
            "ReportSmall", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.8, leading=10.4, textColor=MUTED,
        ),
        "caption": ParagraphStyle(
            "ReportCaption", parent=base["Normal"], fontName="Helvetica",
            fontSize=8, leading=10.5, textColor=MUTED, alignment=1, spaceBefore=3,
        ),
        "meta_label": ParagraphStyle(
            "MetaLabel", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=7.4, leading=9.6, textColor=MUTED,
        ),
        "meta_value": ParagraphStyle(
            "MetaValue", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.6, leading=11, textColor=INK,
        ),
        "notice": ParagraphStyle(
            "Notice", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.4, leading=11.4, textColor=colors.HexColor("#78350f"),
        ),
        "warn": ParagraphStyle(
            "Warn", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.4, leading=11.4, textColor=DARK_RED,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.8, leading=12, textColor=INK,
        ),
        "cell_small": ParagraphStyle(
            "CellSmall", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.8, leading=10.4, textColor=MUTED,
        ),
        "cell_center": ParagraphStyle(
            "CellCenter", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=12, textColor=NAVY, alignment=1,
        ),
        "notes": ParagraphStyle(
            "Notes", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.8, leading=12.2, textColor=INK,
        ),
    }


def _fitted_image(png_bytes: bytes | None, max_width: float, max_height: float) -> Image | None:
    """Create a ReportLab Image scaled to fit a box, keeping its aspect ratio."""
    if not png_bytes:
        return None
    try:
        with PILImage.open(io.BytesIO(png_bytes)) as probe:
            width_px, height_px = probe.size
        if width_px <= 0 or height_px <= 0:
            return None
        scale = min(max_width / width_px, max_height / height_px)
        flowable = Image(
            io.BytesIO(png_bytes),
            width=width_px * scale,
            height=height_px * scale,
        )
        flowable.hAlign = "CENTER"
        return flowable
    except Exception:
        return None


def _footer(report_id: str):
    def draw(canvas, doc) -> None:  # noqa: ANN001 - ReportLab callback signature
        canvas.saveState()
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 13 * mm, PAGE_WIDTH - MARGIN, 13 * mm)
        canvas.setFont("Helvetica", 7.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            MARGIN,
            9 * mm,
            "Doctor's Handwritten Prescription Recognition System  |  Academic demo - not a medical document",
        )
        canvas.drawRightString(
            PAGE_WIDTH - MARGIN,
            9 * mm,
            f"Report {report_id}  |  Page {canvas.getPageNumber()}",
        )
        canvas.restoreState()

    return draw


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #
def _notice_box(text: str, styles: dict[str, ParagraphStyle], *, warning: bool = False) -> Table:
    style = styles["warn"] if warning else styles["notice"]
    table = Table([[_paragraph(text, style)]], colWidths=[CONTENT_WIDTH])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG if warning else NOTE_BG),
                ("BOX", (0, 0), (-1, -1), 0.8, WARN_BORDER if warning else NOTE_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _meta_table(
    rows: list[list[str]], styles: dict[str, ParagraphStyle]
) -> Table:
    """4-column metadata table: label | value | label | value."""
    data = []
    for label_a, value_a, label_b, value_b in rows:
        data.append(
            [
                _paragraph(label_a, styles["meta_label"]),
                _paragraph(value_a, styles["meta_value"]),
                _paragraph(label_b, styles["meta_label"]),
                _paragraph(value_b, styles["meta_value"]),
            ]
        )
    widths = [26 * mm, 62 * mm, 30 * mm, CONTENT_WIDTH - 26 * mm - 62 * mm - 30 * mm]
    table = Table(data, colWidths=widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _image_cell(
    png_bytes: bytes | None,
    caption: str,
    max_width: float,
    max_height: float,
    styles: dict[str, ParagraphStyle],
) -> list[Any]:
    image = _fitted_image(png_bytes, max_width, max_height)
    if image is None:
        return [Spacer(1, 6), _paragraph(caption + " (image not available)", styles["caption"])]
    return [image, _paragraph(caption, styles["caption"])]


def _images_section(
    page_image_png: bytes | None,
    enhanced_image_png: bytes | None,
    styles: dict[str, ParagraphStyle],
) -> list[Any]:
    flowables: list[Any] = []
    if not page_image_png and not enhanced_image_png:
        return flowables

    flowables.append(_paragraph("Prescription image", styles["h2"]))
    if page_image_png and enhanced_image_png:
        gap = 6 * mm
        half = (CONTENT_WIDTH - gap) / 2
        left = _image_cell(
            page_image_png, "Original image (pixels fed to the CNN)", half, 250, styles
        )
        right = _image_cell(
            enhanced_image_png,
            "OpenCV enhanced: denoise + CLAHE (readability only)",
            half,
            250,
            styles,
        )
        table = Table([[left, right]], colWidths=[half, half])
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        flowables.append(table)
    else:
        png = page_image_png or enhanced_image_png
        caption = (
            "Uploaded prescription (working copy)"
            if page_image_png
            else "OpenCV enhanced image (readability only)"
        )
        flowables.extend(_image_cell(png, caption, CONTENT_WIDTH, 320, styles))
    return flowables


def _top3_text(top_k: list[dict[str, Any]]) -> str:
    if not top_k:
        return "-"
    parts = []
    for rank, entry in enumerate(top_k[:3], start=1):
        label = _safe(entry.get("label", "?"))
        confidence = float(entry.get("confidence", 0.0))
        parts.append(f"{rank}) {label} {confidence:.2f}%")
    return "    ".join(parts)


def _item_card(
    number: int,
    item: dict[str, Any],
    styles: dict[str, ParagraphStyle],
) -> KeepTogether:
    final_label = _safe(item.get("final_label") or "(no name chosen)")
    predicted_label = _safe(item.get("predicted_label") or "?")
    confidence = float(item.get("predicted_confidence", 0.0))
    corrected = bool(item.get("corrected"))
    band = confidence_band(confidence)

    if corrected:
        status = (
            "<font color='#b45309'><b>Manually corrected by reviewer</b></font>"
            f" &nbsp;(CNN had predicted: <b>{predicted_label}</b>)"
        )
        accent = AMBER
    else:
        status = "<font color='#0f766e'><b>Confirmed as CNN prediction</b></font>"
        accent = TEAL

    details: list[Any] = [
        _rich(
            f"<font color='#475569' size='8'>Final medicine name</font><br/>"
            f"<font color='#1f3a5f' size='12'><b>{final_label}</b></font>",
            styles["cell"],
        ),
        Spacer(1, 2),
        _rich(status, styles["cell"]),
        _rich(
            f"CNN prediction: <b>{predicted_label}</b> &mdash; {confidence:.2f}% confidence "
            f"({band} band)",
            styles["cell"],
        ),
        Spacer(1, 1),
        _rich(f"CNN top-3: {_top3_text(item.get('top_k', []))}", styles["cell_small"]),
    ]

    crop = _fitted_image(item.get("crop_png"), 38 * mm, 26 * mm)
    crop_cell: Any = crop if crop is not None else _paragraph("(no crop image)", styles["cell_small"])

    widths = [11 * mm, 44 * mm, CONTENT_WIDTH - 55 * mm]
    table = Table(
        [[_paragraph(str(number), styles["cell_center"]), crop_cell, details]],
        colWidths=widths,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LINEBEFORE", (0, 0), (0, 0), 3.2, accent),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return KeepTogether([table, Spacer(1, 5)])


def _notes_box(notes: str, styles: dict[str, ParagraphStyle]) -> Table:
    text = _safe(notes.strip()).replace("\n", "<br/>")
    table = Table([[_rich(text, styles["notes"])]], colWidths=[CONTENT_WIDTH])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


# --------------------------------------------------------------------------- #
# Public function
# --------------------------------------------------------------------------- #
def build_report_pdf(
    items: list[dict[str, Any]],
    *,
    source_filename: str = "",
    page_image_png: bytes | None = None,
    enhanced_image_png: bytes | None = None,
    model_name: str = "Handwritten prescription CNN",
    model_filename: str = "",
    num_classes: int | None = None,
    notes: str = "",
    model_warning: str | None = None,
    generated_at: datetime | None = None,
    report_id: str | None = None,
) -> bytes:
    """Build the PDF report and return it as bytes.

    ``items`` is a list of dicts as produced by ``core.review.report_item``:
        crop_png, predicted_label, predicted_confidence, top_k, final_label, corrected
    """
    generated_at = generated_at or datetime.now()
    report_id = report_id or uuid.uuid4().hex[:8].upper()
    styles = _make_styles()
    stats = summarize(items)

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=19 * mm,
        title="Prescription Recognition Report",
        author="Doctor's Handwritten Prescription Recognition System",
        subject="Academic CNN-assisted prescription reading report",
    )
    footer = _footer(report_id)
    story: list[Any] = []

    # --- Title -----------------------------------------------------------
    story.append(_paragraph("Prescription Recognition Report", styles["title"]))
    story.append(
        _paragraph(
            f"Doctor's Handwritten Prescription Recognition System  |  Generated "
            f"{generated_at.strftime('%d %b %Y, %H:%M')}  |  Report ID {report_id}",
            styles["subtitle"],
        )
    )

    # --- Metadata --------------------------------------------------------
    classes_text = str(num_classes) if num_classes is not None else "not provided"
    story.append(
        _meta_table(
            [
                [
                    "Source image",
                    source_filename or "(not provided)",
                    "Report ID",
                    report_id,
                ],
                [
                    "Model file",
                    model_filename or "(not provided)",
                    "Model",
                    model_name,
                ],
                [
                    "Classes",
                    classes_text,
                    "Generated",
                    generated_at.strftime("%d %b %Y, %H:%M"),
                ],
                [
                    "Medicine entries",
                    str(stats["total"]),
                    "Manually corrected",
                    f"{stats['corrected']} of {stats['total']}",
                ],
            ],
            styles,
        )
    )
    story.append(Spacer(1, 8))

    # --- Disclaimer and optional model warning ----------------------------
    story.append(_notice_box(DISCLAIMER_TEXT, styles))
    if model_warning:
        story.append(Spacer(1, 5))
        story.append(_notice_box("Model health warning: " + model_warning, styles, warning=True))
    story.append(Spacer(1, 6))

    # --- Prescription image ----------------------------------------------
    story.extend(_images_section(page_image_png, enhanced_image_png, styles))

    # --- Medicine list ----------------------------------------------------
    story.append(_paragraph("Recognized medicine names (reviewed)", styles["h2"]))
    if not items:
        story.append(
            _paragraph(
                "No medicine crops were added in this session, so there are no names to list.",
                styles["body"],
            )
        )
    else:
        for number, item in enumerate(items, start=1):
            story.append(_item_card(number, item, styles))

        story.append(Spacer(1, 3))
        story.append(
            _paragraph(
                f"Summary: {stats['total']} medicine entr"
                f"{'y' if stats['total'] == 1 else 'ies'}  |  "
                f"{stats['corrected']} manually corrected  |  "
                f"{stats['unchanged']} confirmed as predicted  |  "
                f"mean CNN confidence {stats['average_confidence']:.2f}%  |  "
                f"{stats['low_confidence']} in the low-confidence band "
                f"(below {int(config.CONFIDENCE_LOW)}%)",
                styles["small"],
            )
        )

    # --- Reviewer notes ---------------------------------------------------
    if notes and notes.strip():
        story.append(_paragraph("Reviewer notes", styles["h2"]))
        story.append(_notes_box(notes, styles))

    # --- Closing statement ------------------------------------------------
    story.append(Spacer(1, 10))
    story.append(
        _paragraph(
            "Confidence scores are raw softmax outputs of the CNN, not calibrated medical "
            "probabilities. This report is an academic record of a human-reviewed session; "
            "it does not contain dosage, frequency, duration or treatment advice. "
            "End of report.",
            styles["small"],
        )
    )

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
