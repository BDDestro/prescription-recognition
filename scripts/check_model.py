"""Inspect the .keras model, its label file and (optionally) a labeled test split.

This script is READ-ONLY: it never trains, saves or edits the model.

Usage (from the project folder, with the venv python):
    python scripts/check_model.py
    python scripts/check_model.py --dataset-root "C:\\path\\to\\dataset folder"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

import config
from core.model_service import ModelError, load_model_service

CHUNK_SIZE = 128


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def print_model_info(service) -> None:
    model = service.model
    line = "=" * 74
    print(line)
    print("MODEL (read-only inspection)")
    print(line)
    print(f"  model file      : {service.model_path}")
    print(f"  model size      : {service.model_path.stat().st_size:,} bytes")
    print(f"  model sha256    : {sha256_of(service.model_path)}")
    if service.ensemble_active:
        print(f"  ensemble file   : {service.ensemble_model_path}")
        print(f"  ensemble sha256 : {sha256_of(service.ensemble_model_path)}")
        print(f"  ensemble input  : {service.ensemble_model.input_shape}")
        print(f"  ensemble output : {service.ensemble_model.output_shape}")
        print(f"  ensemble params : {service.ensemble_model.count_params():,}")
    print(f"  inference       : {len(config.TTA_VIEWS) if config.TTA_ENABLED else 1} TTA views, {len(service.models)} model(s) averaged")
    print(f"  keras name      : {model.name}")
    print(f"  input shape     : {model.input_shape}")
    print(f"  output shape    : {model.output_shape}")
    print(f"  parameters      : {model.count_params():,}")
    print(f"  labels file     : {service.labels_path}")
    print(f"  labels sha256   : {sha256_of(service.labels_path)}")
    print(f"  classes         : {service.num_classes}")
    print(f"  first classes   : {service.labels[:5]}")
    print(f"  last classes    : {service.labels[-5:]}")

    print()
    print(line)
    print("HEALTH CHECK (10 very different synthetic probe images)")
    print(line)
    health = service.health
    print(f"  input sensitivity : {health['sensitivity']:.5f}  (needs >= 0.01)")
    print(f"  peak confidence   : {health['peak_confidence'] * 100:.2f}%  (needs >= 20%)")
    print(f"  mean top conf.    : {health['mean_confidence'] * 100:.2f}%")
    if health["healthy"]:
        print("  verdict           : PASS - the CNN reacts clearly to different inputs")
    else:
        print("  verdict           : FAIL - outputs barely change between very different images")
        print()
        print("  WARNING: " + service.health_warning())


def find_test_split(root: Path) -> tuple[Path, Path]:
    root = root.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    csv_files = sorted(
        p for p in root.rglob("*.csv")
        if "test" in p.name.lower() and "label" in p.name.lower()
    )
    if not csv_files:
        raise FileNotFoundError(f"No testing-labels CSV found under {root}")
    csv_path = csv_files[0]
    image_dirs = [p for p in csv_path.parent.iterdir() if p.is_dir()]
    if not image_dirs:
        raise FileNotFoundError(f"No image folder found next to {csv_path}")
    return csv_path, image_dirs[0]


def evaluate_test_split(service, csv_path: Path, image_dir: Path) -> dict:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    line = "=" * 74
    print()
    print(line)
    print("LABELED TEST SPLIT")
    print(line)
    print(f"  labels csv    : {csv_path}")
    print(f"  images folder : {image_dir}")
    print(f"  rows          : {len(rows)}")

    columns = list(rows[0].keys()) if rows else []
    if not columns:
        raise ValueError(f"{csv_path} is empty")
    image_col = next(
        (c for c in columns if c.strip().lower() in ("image", "filename", "file", "path")),
        columns[0],
    )
    label_col = next((c for c in columns if c.strip().upper() == "MEDICINE_NAME"), None)
    if label_col is None:
        raise ValueError(f"No MEDICINE_NAME column in {csv_path}. Columns: {columns}")

    truths: list[str] = []
    predicted: list[str] = []
    confidences: list[float] = []
    top3_hits: list[bool] = []
    missing = unknown = 0
    crops: list[np.ndarray] = []
    chunk_truth: list[str] = []

    def flush() -> None:
        if not crops:
            return
        results = service.predict_many(crops, top_k=3)
        for result, truth in zip(results, chunk_truth):
            truths.append(truth)
            predicted.append(result["label"])
            confidences.append(float(result["confidence"]))
            top3_hits.append(truth in [entry["label"] for entry in result["top_k"]])
        crops.clear()
        chunk_truth.clear()

    for row in rows:
        name = str(row[image_col]).strip()
        truth = str(row[label_col]).strip()
        if truth not in service.labels:
            unknown += 1
            continue
        path = image_dir / name
        if not path.is_file():
            matches = list(image_dir.rglob(Path(name).name))
            if not matches:
                missing += 1
                continue
            path = matches[0]
        try:
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        except OSError:
            image = None
        if image is None:
            missing += 1
            continue
        crops.append(image)
        chunk_truth.append(truth)
        if len(crops) >= CHUNK_SIZE:
            flush()
    flush()

    total = len(truths)
    if total == 0:
        raise ValueError("No test images could be read.")
    correct = np.asarray([p == t for p, t in zip(predicted, truths)])
    conf = np.asarray(confidences, dtype=np.float64)
    counts = Counter(predicted)
    accuracy = float(correct.mean())
    top3_accuracy = float(np.mean(top3_hits))
    chance = 100.0 / service.num_classes

    print(f"  evaluated     : {total} (missing files: {missing}, unknown labels: {unknown})")
    print(f"  top-1 accuracy: {accuracy * 100:.2f}%  ({int(correct.sum())}/{total})")
    print(f"  top-3 accuracy: {top3_accuracy * 100:.2f}%")
    print(
        f"  confidence    : mean {conf.mean():.2f}% | "
        f"correct {conf[correct].mean() if correct.any() else float('nan'):.2f}% | "
        f"wrong {conf[~correct].mean() if (~correct).any() else float('nan'):.2f}%"
    )
    print(f"  confidence range: {conf.min():.2f}% .. {conf.max():.2f}%")
    print(f"  distinct predicted classes: {len(counts)} of {service.num_classes}")
    print(f"  most predicted: {counts.most_common(5)}")
    print(f"  (random guessing would give about {chance:.2f}% top-1 accuracy)")
    if accuracy < max(0.05, chance * 3 / 100.0) or len(counts) <= 3:
        print("  VERDICT: chance-level performance -> this model file is NOT usable for recognition.")
    else:
        print("  VERDICT: the model is clearly learning signal from the images.")
    return {
        "total": total,
        "accuracy": accuracy,
        "top3_accuracy": top3_accuracy,
        "distinct_classes": len(counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional folder that contains Testing/testing_labels.csv and testing_words/.",
    )
    args = parser.parse_args()

    print("Loading model (read-only)...")
    try:
        service = load_model_service(config.MODEL_PATH, config.LABELS_PATH)
    except ModelError as exc:
        print(f"ERROR: {exc}")
        return 2

    print_model_info(service)

    if args.dataset_root is not None:
        try:
            csv_path, image_dir = find_test_split(args.dataset_root)
            evaluate_test_split(service, csv_path, image_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}")
            return 2

    print()
    print("Done. The model and label files were NOT modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
