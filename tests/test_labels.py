"""Tests for core.labels - the medicine label file loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import config
from core.labels import LabelError, load_labels, parse_labels


def test_project_label_file_has_the_78_training_classes() -> None:
    labels = load_labels(config.LABELS_PATH, num_classes=78)
    assert len(labels) == 78
    assert labels[:4] == ["Ace", "Aceta", "Alatrol", "Amodis"]
    assert labels[-3:] == ["Trilock", "Vifas", "Zithrin"]
    assert len(set(labels)) == 78
    # Classes were sorted alphabetically during training: the order matters.
    assert labels == sorted(labels)


def test_plain_list_shape() -> None:
    assert parse_labels(["Ace", "Napa", "Zithrin"], num_classes=3) == ["Ace", "Napa", "Zithrin"]


def test_wrapped_list_shape() -> None:
    raw = {"labels": ["Ace", "Napa"]}
    assert parse_labels(raw, num_classes=2) == ["Ace", "Napa"]


def test_index_to_label_shape_is_sorted_by_index() -> None:
    raw = {"2": "Zithrin", "0": "Ace", "1": "Napa"}
    assert parse_labels(raw, num_classes=3) == ["Ace", "Napa", "Zithrin"]


def test_label_to_index_shape_is_sorted_by_index() -> None:
    raw = {"Zithrin": 2, "Ace": 0, "Napa": 1}
    assert parse_labels(raw, num_classes=3) == ["Ace", "Napa", "Zithrin"]


def test_count_mismatch_is_rejected() -> None:
    with pytest.raises(LabelError, match="3 names but the model outputs 78"):
        parse_labels(["A", "B", "C"], num_classes=78)


def test_duplicates_empty_names_and_gaps_are_rejected() -> None:
    with pytest.raises(LabelError, match="duplicate"):
        parse_labels(["Ace", "Ace"], num_classes=2)
    with pytest.raises(LabelError, match="empty"):
        parse_labels(["Ace", "  "], num_classes=2)
    with pytest.raises(LabelError, match="without gaps"):
        parse_labels({"0": "Ace", "2": "Napa"}, num_classes=2)
    with pytest.raises(LabelError, match="JSON list or object"):
        parse_labels("Ace", num_classes=1)
    with pytest.raises(LabelError, match="empty"):
        parse_labels([], num_classes=0)


def test_load_labels_from_disk_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(["Ace", "Napa"]), encoding="utf-8")
    assert load_labels(path, num_classes=2) == ["Ace", "Napa"]

    with pytest.raises(LabelError, match="not found"):
        load_labels(tmp_path / "missing.json", num_classes=2)

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(LabelError, match="Could not read"):
        load_labels(broken, num_classes=2)
