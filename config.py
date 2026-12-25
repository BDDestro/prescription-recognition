"""Central settings for the Prescription Recognition app.

Every module imports its paths and tunables from here, so there is only one
place to look when something needs to change.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    """Read a path from an environment variable, or use the default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


# --- Files ---------------------------------------------------------------
MODEL_PATH = _env_path("MODEL_PATH", BASE_DIR / "model" / "prescription_cnn_model.keras")
LABELS_PATH = _env_path("LABELS_PATH", BASE_DIR / "model" / "prescription_cnn_labels.json")

# --- Ensemble of our own from-scratch runs (validation-chosen) ------------
# Run 9 (MODEL_PATH) and run 8 are two independent from-scratch trainings of the
# same 4-block CNN (different epoch budget only). Their TTA probabilities are
# averaged: Validation 81.54 % (vs 79.49 % run 9 alone), official Testing
# 70.64 % top-1 / 84.36 % top-3 (vs 67.56 % / 83.21 % run 9 alone).
# Chosen on the official Validation split among all non-empty subsets of the
# saved runs; the Testing split was reported once afterwards. Run 8 lives in
# prescription_cnn_fresh/kaggle_runs/run8/. Set ENSEMBLE_ENABLED = False (or
# remove the file) to fall back to run 9 alone.
ENSEMBLE_ENABLED = True
ENSEMBLE_MODEL_PATH = _env_path("ENSEMBLE_MODEL_PATH", BASE_DIR / "model" / "prescription_cnn_model_run8.keras")

# --- Model input (must match the training notebook) ----------------------
# Run 9 of the training project (prescription_cnn_fresh): grayscale ->
# aspect-preserving letterbox onto a black square -> /255.0 -> float32.
IMAGE_SIZE = (192, 192)  # width, height
TOP_K = 3

# --- Test-time augmentation (TTA) ----------------------------------------
# Inference-time averaging over small geometric views of the SAME crop. The
# model file is not changed and nothing is retrained. The view set was chosen
# on the official Validation split only (see prescription_cnn_fresh/README.md):
#   original + shifts +/-8 % of the canvas + rotations +/-8 deg + zoom +/-8 %
#   + four +/-3 % diagonal shifts  -> 13 views, arithmetic mean of the softmax
# vector. Validation top-1 rose 73.97 % -> 79.49 %; the untouched official
# Testing split rose 61.28 % -> 67.56 % (527/780).
TTA_ENABLED = True
# How many view rows are sent through the CNN at once. 156 crops x 13 views
# would be 2,028 rows in a single call and can exhaust memory on a laptop;
# chunking changes nothing about the averaged probabilities.
PREDICT_CHUNK = 64
TTA_VIEWS = (
    (0.0, 0.0, 0.0, 0.0),      # original crop
    (0.08, 0.0, 0.0, 0.0), (-0.08, 0.0, 0.0, 0.0),
    (0.0, 0.08, 0.0, 0.0), (0.0, -0.08, 0.0, 0.0),
    (0.0, 0.0, 8.0, 0.0), (0.0, 0.0, -8.0, 0.0),
    (0.0, 0.0, 0.0, 0.08), (0.0, 0.0, 0.0, -0.08),
    (0.03, 0.03, 0.0, 0.0), (-0.03, -0.03, 0.0, 0.0),
    (0.03, -0.03, 0.0, 0.0), (-0.03, 0.03, 0.0, 0.0),
)

# --- Upload limits --------------------------------------------------------
ALLOWED_UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
MAX_UPLOAD_MB = 10
MAX_IMAGE_PIXELS = 30_000_000
# Large phone photos are scaled down once on upload (aspect ratio kept).
MAX_WORKING_SIDE = 1600

# --- OpenCV enhancement defaults (same idea as the training notebook) ----
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
DENOISE_STRENGTH = 10.0

# --- Confidence bands (percent) ------------------------------------------
CONFIDENCE_LOW = 50.0
CONFIDENCE_MEDIUM = 80.0

DISCLAIMER = (
    "Academic demonstration only. Predictions come from a CNN trained on a small "
    "set of handwritten medicine names and can be wrong. Every name must be checked "
    "by a qualified person. This app does not give dosage, frequency or treatment advice."
)
