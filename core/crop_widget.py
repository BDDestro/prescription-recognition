"""Python wrapper for the drag-to-crop canvas (a Streamlit v2 component).

The widget is plain HTML + CSS + JavaScript stored in components/crop_canvas/.
It loads no CDN resources, so it works offline. It shows the prescription
image and lets the user drag a rectangle around ONE medicine name; the
rectangle comes back as fractions of the image (0..1).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from streamlit.components.v2 import component as _declare_component

COMPONENT_DIR = Path(__file__).resolve().parents[1] / "components" / "crop_canvas"
COMPONENT_NAME = "prescription_crop_canvas"


@lru_cache(maxsize=1)
def _assets() -> tuple[str, str, str]:
    html = (COMPONENT_DIR / "index.html").read_text(encoding="utf-8")
    css = (COMPONENT_DIR / "style.css").read_text(encoding="utf-8")
    js = (COMPONENT_DIR / "script.js").read_text(encoding="utf-8")
    return html, css, js


def render_crop_canvas(
    *,
    key: str,
    image_data_url: str,
    box: dict[str, float] | None,
    max_height: int = 520,
) -> dict[str, Any] | None:
    """Show the crop canvas and return its latest value.

    Returns None or a dict like:
        {"x1": 0.10, "y1": 0.20, "x2": 0.45, "y2": 0.33,
         "cleared": False, "nonce": 1734...}
    ("cleared": True) means the user pressed "Clear selection".
    """
    html, css, js = _assets()
    crop_component = _declare_component(COMPONENT_NAME, html=html, css=css, js=js)
    result = crop_component(
        key=key,
        data={"image": image_data_url, "box": box, "max_height": int(max_height)},
        default={"box": None},
        width="stretch",
        height="content",
        on_box_change=lambda: None,
    )
    value = getattr(result, "box", None)
    return value if isinstance(value, dict) else None
