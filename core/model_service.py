"""Loading the trained CNN and classifying single, manually cropped medicine words.

The model is loaded READ-ONLY. Nothing in this module saves, fits or edits the
.keras file — it only calls ``model(batch, training=False)`` to predict.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

# Keep TensorFlow quiet and make sure Keras uses the TensorFlow backend.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

import config
from core.labels import LabelError, load_labels


class ModelError(RuntimeError):
    """Raised when the model or its label file cannot be used."""


def preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Turn ONE OpenCV crop (BGR / BGRA / gray, uint8) into the training input.

    Training recipe (from the Kaggle notebook that produced the shipped model,
    run 9 of ``prescription_cnn_fresh``):
        grayscale -> aspect-preserving letterbox to 192 x 192 -> divide by 255.0

    It mirrors the notebook's ``preprocess_image`` exactly:

    1. decode as 8-bit grayscale;
    2. resize so the LONGER side fits 192 while keeping the aspect ratio
       (INTER_AREA when shrinking, INTER_CUBIC when enlarging, no resize when
       the crop is already the target size);
    3. paste the result in the centre of a 192 x 192 black canvas (fill 0);
    4. divide by 255.0 and return float32 in [0, 1].

    The crop is never stretched to a square and no CLAHE / denoising is
    applied here (enhancement is only for the human-viewed preview).

    Returns a float32 array of shape (192, 192) with values in [0, 1].
    """
    return letterbox_canvas(crop_bgr).astype(np.float32) / 255.0


def letterbox_canvas(crop_bgr: np.ndarray) -> np.ndarray:
    """Grayscale -> aspect-preserving letterbox -> centred uint8 canvas (192x192).

    Same steps as :func:`preprocess_crop` (steps 1-3), stopping before the
    ``/ 255.0`` scaling. TTA warps this uint8 canvas and then divides by 255,
    so every view is computed on the same 8-bit canvas the model was trained on.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("Cannot preprocess an empty crop.")
    if crop_bgr.ndim == 2:
        gray = crop_bgr
    elif crop_bgr.shape[2] == 4:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    size = int(config.IMAGE_SIZE[0])
    height, width = gray.shape
    scale = min(size / float(width), size / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    if (new_w, new_h) != (width, height):
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    else:
        resized = gray

    canvas = np.zeros((size, size), dtype=np.uint8)  # black padding, same as training
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _warp_view(canvas: np.ndarray, dx: float, dy: float, rot: float, zoom: float) -> np.ndarray:
    """One geometric TTA view of a uint8 letterbox canvas -> normalised float32.

    The view is built with cv2.warpAffine around the canvas centre: rotate by
    ``rot`` degrees, scale by ``1 + zoom``, then translate by ``dx * size`` /
    ``dy * size`` pixels. Pixels moved in from outside are fill 0 (black), the
    same fill used by the letterbox padding during training, and the result is
    divided by 255.0 exactly like the training pipeline.
    """
    size = canvas.shape[0]
    matrix = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), rot, 1.0 + zoom)
    matrix[0, 2] += dx * size
    matrix[1, 2] += dy * size
    warped = cv2.warpAffine(
        canvas, matrix, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return warped.astype(np.float32) / 255.0


def tta_views(crop_bgr: np.ndarray) -> np.ndarray:
    """Stack the configured TTA views of one crop: float32 (V, H, W).

    View 0 is the plain training input (no warp). The remaining views are the
    geometric views in ``config.TTA_VIEWS``. With ``config.TTA_ENABLED = False``
    only view 0 is returned, which is exactly the plain single-pass prediction.
    """
    canvas = letterbox_canvas(crop_bgr)
    views = [canvas.astype(np.float32) / 255.0]
    if config.TTA_ENABLED:
        for dx, dy, rot, zoom in config.TTA_VIEWS:
            if dx == 0.0 and dy == 0.0 and rot == 0.0 and zoom == 0.0:
                continue  # the original is already view 0
            views.append(_warp_view(canvas, dx, dy, rot, zoom))
    return np.stack(views, axis=0).astype(np.float32)


def to_probabilities(raw_output: np.ndarray) -> np.ndarray:
    """Make one row of model output a clean probability vector that sums to 1."""
    row = np.asarray(raw_output, dtype=np.float64).reshape(-1)
    row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    if row.min() < 0.0 or abs(float(row.sum()) - 1.0) > 0.05:
        # Looks like raw logits (no softmax layer): apply softmax ourselves.
        shifted = row - row.max()
        exp = np.exp(shifted)
        row = exp / exp.sum()
    else:
        row = np.clip(row, 0.0, None)
        total = float(row.sum())
        row = row / total if total > 0 else np.full(row.size, 1.0 / row.size)
    return row


class ModelService:
    """One loaded Keras model plus its labels and a small health check.

    An optional second model of the same architecture (``ensemble_model``) can
    be attached; predictions are then the arithmetic mean of the TTA-averaged
    probability vectors of both models. With ``ensemble_model=None`` the
    service behaves exactly as a single-model predictor.
    """

    def __init__(
        self,
        model: Any,
        labels: list[str],
        model_path: Path,
        labels_path: Path,
        ensemble_model: Any = None,
        ensemble_model_path: Path | None = None,
    ) -> None:
        self.model = model
        self.labels = labels
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.ensemble_model = ensemble_model
        self.ensemble_model_path = Path(ensemble_model_path) if ensemble_model_path else None
        self._lock = threading.Lock()
        self.health: dict[str, Any] = {}

    # ------------------------------------------------------------------ info
    @property
    def num_classes(self) -> int:
        return len(self.labels)

    @property
    def input_size(self) -> tuple[int, int]:
        return config.IMAGE_SIZE

    @property
    def models(self) -> list[Any]:
        """The model(s) actually used for a prediction, in averaging order."""
        return [self.model] + ([self.ensemble_model] if self.ensemble_model is not None else [])

    @property
    def ensemble_active(self) -> bool:
        return self.ensemble_model is not None

    # ------------------------------------------------------------- inference
    def _forward(self, model: Any, batch: np.ndarray, chunk: int | None = None) -> np.ndarray:
        """Run ONE model on a batch, in chunks of ``chunk`` rows (one call at a time)."""
        if chunk is None:
            chunk = config.PREDICT_CHUNK
        n_rows = batch.shape[0]
        chunk = max(1, int(chunk))
        if n_rows <= chunk:
            with self._lock:
                output = model(batch, training=False)
            return np.asarray(output, dtype=np.float64)
        parts = []
        for start in range(0, n_rows, chunk):
            with self._lock:
                part = model(batch[start : start + chunk], training=False)
            parts.append(np.asarray(part, dtype=np.float64))
        return np.concatenate(parts, axis=0)

    def _run_model(self, batch: np.ndarray, chunk: int | None = None) -> np.ndarray:
        """Forward pass of the PRIMARY model (used by tests and the health probe)."""
        return self._forward(self.model, batch, chunk)

    def _average_views(self, batch: np.ndarray, n_crops: int, n_views: int) -> np.ndarray:
        """Average over the views of each crop, then over the models -> (n_crops, C).

        For one model this is exactly ``outputs.reshape(n_crops, n_views, C).mean(axis=1)``,
        the arithmetic mean of the softmax vectors of the TTA views.
        """
        total = None
        for model in self.models:
            outputs = self._forward(model, batch)
            averaged = outputs.reshape(n_crops, n_views, -1).mean(axis=1)
            total = averaged if total is None else total + averaged
        return total / len(self.models)

    def predict(self, crop_bgr: np.ndarray, top_k: int = config.TOP_K) -> dict[str, Any]:
        """Classify one crop and return the top prediction plus the top-k list.

        Example result:
            {"label": "Napa", "confidence": 91.25,
             "top_k": [{"label": "Napa", "confidence": 91.25}, ...]}
        Confidence values are percentages (0-100), rounded to two decimals.
        """
        k = max(1, min(int(top_k), self.num_classes))
        views = tta_views(crop_bgr)  # (V, H, W); view 0 is the plain training input
        batch = views[..., np.newaxis].astype(np.float32)  # (V, H, W, 1)
        probabilities = to_probabilities(self._average_views(batch, 1, views.shape[0])[0])

        order = np.argsort(probabilities)[::-1][:k]
        top = [
            {
                "label": self.labels[int(index)],
                "confidence": round(float(probabilities[int(index)]) * 100.0, 2),
            }
            for index in order
        ]
        return {"label": top[0]["label"], "confidence": top[0]["confidence"], "top_k": top}

    def predict_many(self, crops: list[np.ndarray], top_k: int = config.TOP_K) -> list[dict[str, Any]]:
        """Classify several crops in one forward pass (same result as predict)."""
        if not crops:
            return []
        k = max(1, min(int(top_k), self.num_classes))
        # Every crop gets the same V TTA views; all N*V views run per model.
        all_views = np.stack([tta_views(crop) for crop in crops])  # (N, V, H, W)
        n_crops, n_views = all_views.shape[0], all_views.shape[1]
        batch = all_views.reshape(n_crops * n_views, *all_views.shape[2:])[..., np.newaxis].astype(np.float32)
        outputs = self._average_views(batch, n_crops, n_views)
        results: list[dict[str, Any]] = []
        for row in outputs:
            probabilities = to_probabilities(row)
            order = np.argsort(probabilities)[::-1][:k]
            top = [
                {
                    "label": self.labels[int(index)],
                    "confidence": round(float(probabilities[int(index)]) * 100.0, 2),
                }
                for index in order
            ]
            results.append({"label": top[0]["label"], "confidence": top[0]["confidence"], "top_k": top})
        return results

    # ---------------------------------------------------------- health check
    def run_health_check(self) -> dict[str, Any]:
        """Feed very different test images to the CNN and see if it reacts.

        A working classifier gives clearly different outputs for black, white,
        random-noise and synthetic ink-stroke images. A model that was saved
        before training finished (or collapsed during training) gives almost
        the same, flat output for everything. This check catches that without
        needing the training dataset.
        """
        rng = np.random.default_rng(12345)
        size = config.IMAGE_SIZE
        probes: list[np.ndarray] = [
            np.zeros(size, dtype=np.float32),
            np.ones(size, dtype=np.float32),
        ]
        for _ in range(4):
            probes.append(rng.random(size, dtype=np.float32))
        for _ in range(4):
            # White "paper" with a few dark "pen strokes".
            canvas = np.full(size, 0.94, dtype=np.float32)
            for _ in range(3):
                x0 = int(rng.integers(8, size[0] - 30))
                y0 = int(rng.integers(8, size[1] - 8))
                width = int(rng.integers(20, 60))
                height = int(rng.integers(2, 5))
                canvas[y0 : y0 + height, x0 : min(size[0], x0 + width)] = 0.08
            probes.append(canvas)
        batch = np.stack(probes)[..., np.newaxis].astype(np.float32)

        outputs = np.mean([self._forward(model, batch) for model in self.models], axis=0)
        outputs = outputs.reshape(len(probes), -1)
        best_per_probe = outputs.max(axis=1)
        sensitivity = float(outputs.std(axis=0).max())
        peak_confidence = float(best_per_probe.max())
        mean_confidence = float(best_per_probe.mean())

        healthy = bool(sensitivity >= 0.01 and peak_confidence >= 0.20)
        self.health = {
            "healthy": healthy,
            "sensitivity": round(sensitivity, 5),
            "peak_confidence": round(peak_confidence, 4),
            "mean_confidence": round(mean_confidence, 4),
            "probes": len(probes),
        }
        return self.health

    def health_warning(self) -> str | None:
        """Plain-language warning when the health check failed, otherwise None."""
        if not self.health or self.health.get("healthy", True):
            return None
        return (
            "The CNN returned almost the same, low-confidence scores for very different "
            f"test images (input sensitivity {self.health['sensitivity']:.4f}, peak "
            f"confidence {self.health['peak_confidence'] * 100:.1f}%). This usually means "
            "the model file was saved before training finished or training collapsed. "
            "Predictions are shown as they are, but they are probably meaningless. "
            "Replace model/prescription_cnn_model.keras with a properly trained model "
            "that has the same 78 classes in the same order."
        )


def load_model_service(
    model_path: str | Path | None = None,
    labels_path: str | Path | None = None,
) -> ModelService:
    """Load the .keras model and the labels ONCE and return a ready ModelService."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH
    labels_path = Path(labels_path) if labels_path else config.LABELS_PATH

    if not model_path.is_file():
        raise ModelError(
            f"Model file not found: {model_path}. Copy your trained .keras file there."
        )
    try:
        import keras
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ModelError(
            "TensorFlow/Keras is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        model = keras.models.load_model(str(model_path), compile=False)
    except Exception as exc:
        raise ModelError(f"Could not load the Keras model at {model_path}: {exc}") from exc

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    if not output_shape or output_shape[-1] is None:
        raise ModelError("Could not read the number of classes from the model output shape.")
    num_classes = int(output_shape[-1])

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    expected_input = (*config.IMAGE_SIZE, 1)
    if tuple(input_shape[1:]) != expected_input:
        raise ModelError(
            f"The model expects input shape {tuple(input_shape[1:])}, but this app "
            f"prepares {expected_input} images (grayscale {config.IMAGE_SIZE[0]} x {config.IMAGE_SIZE[1]})."
        )

    try:
        labels = load_labels(labels_path, num_classes=num_classes)
    except LabelError as exc:
        raise ModelError(str(exc)) from exc

    # Optional second model (same architecture, same labels, same input shape).
    ensemble_model = None
    ensemble_model_path = None
    if getattr(config, "ENSEMBLE_ENABLED", False):
        candidate = Path(getattr(config, "ENSEMBLE_MODEL_PATH", ""))
        if candidate.is_file():
            try:
                ensemble_candidate = keras.models.load_model(str(candidate), compile=False)
            except Exception as exc:
                raise ModelError(f"Could not load the ensemble Keras model at {candidate}: {exc}") from exc
            try:
                e_out = ensemble_candidate.output_shape
                if isinstance(e_out, list):
                    e_out = e_out[0]
                e_in = ensemble_candidate.input_shape
                if isinstance(e_in, list):
                    e_in = e_in[0]
                if tuple(e_in[1:]) != expected_input or int(e_out[-1]) != num_classes:
                    raise ModelError(
                        f"The ensemble model at {candidate} must have input {expected_input} "
                        f"and {num_classes} outputs, got input {tuple(e_in[1:])} / output {int(e_out[-1])}."
                    )
            except ModelError:
                raise
            except Exception as exc:
                raise ModelError(f"Could not inspect the ensemble model at {candidate}: {exc}") from exc
            ensemble_model = ensemble_candidate
            ensemble_model_path = candidate

    service = ModelService(
        model, labels, model_path, labels_path,
        ensemble_model=ensemble_model, ensemble_model_path=ensemble_model_path,
    )
    try:
        # Warm-up call so the first real prediction is fast.
        service.predict(np.full((64, 64, 3), 255, dtype=np.uint8))
        service.run_health_check()
    except Exception as exc:
        raise ModelError(f"The model loaded but a test prediction failed: {exc}") from exc
    return service
