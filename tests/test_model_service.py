"""Tests for core.model_service (loads TensorFlow, so these are the slow tests).

They use the REAL trained model and labels that ship in model/ and never
write to those files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from core.model_service import (
    ModelError,
    _warp_view,
    letterbox_canvas,
    load_model_service,
    preprocess_crop,
    to_probabilities,
    tta_views,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _synthetic_crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    crop = np.full((60, 170, 3), 240, dtype=np.uint8)
    for _ in range(4):
        x = int(rng.integers(5, 120))
        y = int(rng.integers(8, 44))
        crop[y : y + int(rng.integers(3, 7)), x : x + int(rng.integers(15, 45))] = 20
    return crop


# --------------------------------------------------------------------------- #
# Pure preprocessing helpers (no TensorFlow needed)
# --------------------------------------------------------------------------- #
def test_preprocess_crop_matches_training_pipeline(tmp_path: Path) -> None:
    crop = _synthetic_crop(3)
    result = preprocess_crop(crop)

    assert result.shape == (192, 192)
    assert result.dtype == np.float32
    assert 0.0 <= float(result.min()) and float(result.max()) <= 1.0

    # Exact reference: the training notebook's preprocessing
    # (prescription_cnn_fresh, run 9): grayscale -> aspect-preserving
    # letterbox onto a black 192 x 192 canvas -> / 255.0 -> float32.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    size = config.IMAGE_SIZE[0]
    scale = min(size / float(w), size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    reference = canvas.astype(np.float32) / 255.0
    assert np.array_equal(result, reference)

    # The aspect ratio is preserved (letterbox): the synthetic crop is a wide
    # 60 x 170 strip, so the pasted content is ~68 px tall in the 192 canvas
    # and the rows above/below it are pure black padding.
    assert np.all(result[:50, :] == 0.0)
    assert np.all(result[150:, :] == 0.0)
    assert float(result[60:130, :].max()) > 0.0


def test_preprocess_crop_accepts_grayscale_and_rejects_empty() -> None:
    gray = np.full((40, 90), 128, dtype=np.uint8)
    result = preprocess_crop(gray)
    assert result.shape == (192, 192)
    # 40x90 letterboxed into 192x192: the pasted 192x85 strip keeps value 128
    # and the top/bottom padding is black.
    assert float(result[100:120, :].mean()) == pytest.approx(128 / 255.0, abs=0.01)
    assert float(result[:40, :].max()) == 0.0

    with pytest.raises(ValueError, match="empty"):
        preprocess_crop(np.array([], dtype=np.uint8))


def test_to_probabilities_handles_softmax_and_logits() -> None:
    softmax_like = to_probabilities(np.array([0.1, 0.6, 0.3]))
    assert softmax_like.sum() == pytest.approx(1.0)
    assert softmax_like == pytest.approx([0.1, 0.6, 0.3])

    logits = to_probabilities(np.array([-1.0, 2.0, 0.0]))
    assert logits.sum() == pytest.approx(1.0)
    assert logits.argmax() == 1

    messy = to_probabilities(np.array([np.nan, 0.2, 0.3, -0.1]))
    assert np.isfinite(messy).all()
    assert messy.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Test-time augmentation helpers (no TensorFlow needed)
# --------------------------------------------------------------------------- #
def test_tta_views_first_view_is_plain_training_input() -> None:
    crop = _synthetic_crop(4)
    views = tta_views(crop)
    assert views.ndim == 3  # (V, H, W)
    if config.TTA_ENABLED:
        assert views.shape[0] == 1 + sum(
            1 for v in config.TTA_VIEWS if not (v[0] == 0.0 and v[1] == 0.0 and v[2] == 0.0 and v[3] == 0.0)
        )
    else:
        assert views.shape[0] == 1
    assert views.shape[1:] == (192, 192)
    assert views.dtype == np.float32
    assert np.array_equal(views[0], preprocess_crop(crop))


def test_warp_view_keeps_letterbox_canvas_and_scales_by_255() -> None:
    canvas = letterbox_canvas(_synthetic_crop(5))
    assert canvas.dtype == np.uint8 and canvas.shape == (192, 192)
    warped = _warp_view(canvas, 0.08, 0.0, 0.0, 0.0)
    # Shifted view: the image moved right by ~15 px, the left strip is black fill.
    assert warped.shape == (192, 192) and warped.dtype == np.float32
    assert 0.0 <= float(warped.min()) and float(warped.max()) <= 1.0
    assert float(warped[:, :14].max()) == 0.0
    # Zero transformation is the plain canvas / 255.
    assert np.array_equal(_warp_view(canvas, 0.0, 0.0, 0.0, 0.0), canvas.astype(np.float32) / 255.0)


# --------------------------------------------------------------------------- #
# Real model tests
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def service():
    return load_model_service(config.MODEL_PATH, config.LABELS_PATH)


def test_model_loads_with_matching_labels(service) -> None:
    assert service.num_classes == 78
    assert service.input_size == (192, 192)
    assert len(service.labels) == 78
    assert service.labels[0] == "Ace"
    assert service.labels[-1] == "Zithrin"
    assert service.labels == sorted(service.labels)
    assert service.model.input_shape[1:] == (192, 192, 1)
    assert service.model.output_shape[-1] == 78


def test_ensemble_is_loaded_from_config(service) -> None:
    """The app ships two from-scratch models; both are loaded when present."""
    if config.ENSEMBLE_ENABLED and config.ENSEMBLE_MODEL_PATH.is_file():
        assert service.ensemble_active
        assert len(service.models) == 2
        assert service.ensemble_model is not None
        assert service.ensemble_model.input_shape[1:] == (192, 192, 1)
        assert service.ensemble_model.output_shape[-1] == 78
        assert service.ensemble_model_path == config.ENSEMBLE_MODEL_PATH
    else:
        assert not service.ensemble_active


def test_ensemble_prediction_is_mean_of_both_models_tta(service) -> None:
    """Ensemble = mean over the two models of their view-averaged softmax."""
    if not service.ensemble_active:
        pytest.skip("ensemble model not enabled")
    crop = _synthetic_crop(11)
    views = tta_views(crop)
    batch = views[..., np.newaxis].astype(np.float32)
    per_model = []
    for model in service.models:
        raw = service._forward(model, batch)
        per_model.append(raw.reshape(1, views.shape[0], -1).mean(axis=1)[0])
    expected = np.mean(per_model, axis=0)
    index = int(np.argmax(expected))
    result = service.predict(crop)
    assert result["label"] == service.labels[index]
    assert result["confidence"] == pytest.approx(float(expected[index]) * 100.0, abs=0.02)
    # The two models really are different files / different predictions somewhere.
    assert not np.allclose(per_model[0], per_model[1])


def test_health_check_has_expected_shape(service) -> None:
    health = service.health
    assert set(health) == {"healthy", "sensitivity", "peak_confidence", "mean_confidence", "probes"}
    assert isinstance(health["healthy"], bool)
    assert 0.0 <= health["peak_confidence"] <= 1.0
    assert health["probes"] >= 8
    warning = service.health_warning()
    if health["healthy"]:
        assert warning is None
    else:
        assert warning and "model" in warning.lower()


def test_predict_returns_top3_with_valid_confidences(service) -> None:
    result = service.predict(_synthetic_crop(1))
    assert set(result) == {"label", "confidence", "top_k"}
    assert result["label"] in service.labels
    assert 0.0 <= result["confidence"] <= 100.0
    assert len(result["top_k"]) == 3

    top = result["top_k"]
    assert top[0] == {"label": result["label"], "confidence": result["confidence"]}
    assert [entry["confidence"] for entry in top] == sorted(
        (entry["confidence"] for entry in top), reverse=True
    )
    assert len({entry["label"] for entry in top}) == 3
    assert sum(entry["confidence"] for entry in top) <= 100.01
    for entry in top:
        assert entry["label"] in service.labels
        assert 0.0 <= entry["confidence"] <= 100.0


def test_predict_many_matches_predict(service) -> None:
    crops = [_synthetic_crop(1), _synthetic_crop(2)]
    batch = service.predict_many(crops, top_k=3)
    single = [service.predict(crop, top_k=3) for crop in crops]
    assert batch == single
    assert service.predict_many([]) == []


def test_predict_uses_tta_averaging_not_the_plain_single_pass(service) -> None:
    """The prediction must be the mean of the V view probabilities (over the model(s))."""
    import config as _config

    crop = _synthetic_crop(7)
    views = tta_views(crop)
    batch = views[..., np.newaxis].astype(np.float32)
    per_model = [service._forward(model, batch)[: views.shape[0]].reshape(views.shape[0], -1).mean(axis=0)
                 for model in service.models]
    mean_probs = np.mean(per_model, axis=0)
    expected_index = int(np.argmax(mean_probs))
    result = service.predict(crop)
    assert result["label"] == service.labels[expected_index]
    assert result["confidence"] == pytest.approx(float(mean_probs[expected_index]) * 100.0, abs=0.02)

    if _config.TTA_ENABLED and views.shape[0] > 1:
        # TTA is not silently falling back to the plain single pass.
        plain = service._forward(service.model, batch[:1])[0]
        assert not np.allclose(mean_probs, plain)
        raw0 = service._forward(service.model, batch)
        assert not np.allclose(raw0[0], raw0[1])


def test_disabling_tta_gives_the_plain_single_pass(service, monkeypatch) -> None:
    """With TTA_ENABLED = False the result equals the plain view-0 softmax (mean of models)."""
    import config as _config

    crop = _synthetic_crop(8)
    plain_batch = preprocess_crop(crop)[np.newaxis, :, :, np.newaxis].astype(np.float32)
    plain_probs = np.mean([service._forward(model, plain_batch)[0] for model in service.models], axis=0)

    monkeypatch.setattr(_config, "TTA_ENABLED", False)
    result = service.predict(crop)
    index = int(np.argmax(plain_probs))
    assert result["label"] == service.labels[index]
    assert result["confidence"] == pytest.approx(float(plain_probs[index]) * 100.0, abs=0.02)


def test_predict_many_chunked_equals_single_call(service) -> None:
    """Chunking large batches must not change the averaged probabilities."""
    crops = [_synthetic_crop(1), _synthetic_crop(2), _synthetic_crop(3)]
    chunked = service.predict_many(crops, top_k=3)
    assert chunked == [service.predict(crop, top_k=3) for crop in crops]
    # A chunk size of 1 forces the slow path through the same code.
    import config as _config

    original = _config.PREDICT_CHUNK
    try:
        _config.PREDICT_CHUNK = 1
        forced = service.predict_many(crops, top_k=3)
    finally:
        _config.PREDICT_CHUNK = original
    assert forced == chunked


def test_model_file_is_never_modified_by_loading_or_predicting(service) -> None:
    model_hash = _sha256(config.MODEL_PATH)
    labels_hash = _sha256(config.LABELS_PATH)
    service.predict(_synthetic_crop(5))
    service.run_health_check()
    assert _sha256(config.MODEL_PATH) == model_hash
    assert _sha256(config.LABELS_PATH) == labels_hash


def test_missing_model_and_wrong_label_count_raise_friendly_errors(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="not found"):
        load_model_service(tmp_path / "nope.keras", config.LABELS_PATH)

    wrong_labels = tmp_path / "labels.json"
    wrong_labels.write_text(json.dumps(["A", "B", "C"]), encoding="utf-8")
    with pytest.raises(ModelError, match="3 names but the model outputs 78"):
        load_model_service(config.MODEL_PATH, wrong_labels)
