"""Loading and validating the medicine label file.

A .keras file stores weights and architecture, never the class names, so the
label file has to live beside the model. The ORDER of the names is what
matters: index 0 in this list is class 0 of the CNN's softmax output.

Supported JSON shapes
---------------------
["Ace", "Aceta", ...]              a plain list in model order
{"labels": ["Ace", ...]}           an object that wraps the list
{"0": "Ace", "1": "Aceta", ...}    index -> name
{"Ace": 0, "Aceta": 1, ...}        name -> index (Keras class_indices)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LabelError(ValueError):
    """Raised when the label file is missing, malformed or does not match the model."""


def parse_labels(raw: Any, num_classes: int | None = None) -> list[str]:
    """Turn one of the supported JSON shapes into an ordered list of names."""
    if isinstance(raw, dict):
        for wrapper_key in ("labels", "classes", "class_names", "class_indices"):
            if wrapper_key in raw:
                raw = raw[wrapper_key]
                break

    if isinstance(raw, list):
        labels = [str(item).strip() for item in raw]
    elif isinstance(raw, dict):
        if not raw:
            raise LabelError("The label file is empty.")

        keys_are_indices = all(str(key).strip().lstrip("-").isdigit() for key in raw)
        values_are_indices = all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in raw.values()
        )

        if keys_are_indices:
            pairs = sorted((int(str(key)), str(value).strip()) for key, value in raw.items())
        elif values_are_indices:
            pairs = sorted((value, str(key).strip()) for key, value in raw.items())
        else:
            raise LabelError(
                "Unsupported label file format. Use a list, an index -> name "
                "object, or a name -> index object."
            )

        if [index for index, _ in pairs] != list(range(len(pairs))):
            raise LabelError("Label indices must be 0, 1, 2, ... without gaps.")
        labels = [label for _, label in pairs]
    else:
        raise LabelError("The label file must contain a JSON list or object.")

    if not labels:
        raise LabelError("The label list is empty.")
    if any(not label for label in labels):
        raise LabelError("The label list contains an empty name.")
    if len(set(labels)) != len(labels):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise LabelError(f"The label list contains duplicate names: {duplicates[:5]}")
    if num_classes is not None and len(labels) != num_classes:
        raise LabelError(
            f"The label file has {len(labels)} names but the model outputs "
            f"{num_classes} classes. They must match one-to-one and in the same order."
        )
    return labels


def load_labels(path: str | Path, num_classes: int | None = None) -> list[str]:
    """Read a label JSON file from disk and validate it."""
    path = Path(path)
    if not path.is_file():
        raise LabelError(f"Label file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelError(f"Could not read the label file {path}: {exc}") from exc
    return parse_labels(raw, num_classes=num_classes)
