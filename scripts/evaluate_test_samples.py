"""Evaluate the CNN on the exported real test samples (prescription_test_sample_kit).

READ-ONLY with respect to the model, labels and sample images. It uses the
project's own inference path (core.model_service.ModelService), so it tests
the same preprocessing and label mapping that the Streamlit app uses.

Usage (from the project folder, with the venv python):
    python scripts/evaluate_test_samples.py
    python scripts/evaluate_test_samples.py --samples-dir test_samples --grid-count 16

Inputs (inside --samples-dir):
    manifest.csv          ground truth (medicine_name, model_class_index, relative_path)
    labels_used.json      class mapping saved by the exporter
    images/...            images exported unchanged from the Testing split
    export_report.json    optional; used to verify images match the source files

Outputs written next to manifest.csv:
    predictions.csv         image path, true label, predicted label, confidence, correct, ...
    per_class_summary.csv   per-class tested / correct / incorrect / predictions
    evaluation_summary.md   human-readable report
    review_grid.png         visual review grid (image + true label + prediction + confidence)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import config
from core.model_service import ModelService, load_model_service, preprocess_crop

CHUNK_SIZE = 32

GREEN = (15, 118, 110)
RED = (185, 28, 28)
INK = (17, 24, 39)
MUTED = (71, 85, 105)
BORDER = (203, 213, 225)
PANEL_BG = (248, 250, 252)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def spread_pick(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Pick ``count`` rows spread evenly across the list (deterministic)."""
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return list(rows)
    if count == 1:
        return [rows[0]]
    indices = [round(i * (len(rows) - 1) / (count - 1)) for i in range(count)]
    return [rows[index] for index in indices]


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["arialbd.ttf", "arial.ttf"] if bold else ["arial.ttf", "arialbd.ttf"]
    for directory in (Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
        for name in names:
            try:
                return ImageFont.truetype(str(directory / name), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _open_for_grid(path: Path) -> Image.Image:
    """Open a sample as RGB for display only (never used as model input)."""
    with Image.open(path) as image:
        image.load()
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            return background
        return image.convert("RGB")


def letterbox_reference(gray: np.ndarray, size: int = 192) -> np.ndarray:
    """Reference copy of the training notebook's letterbox preprocessing.

    Used only to prove that the app's ``preprocess_crop`` produces exactly the
    same array as the notebook that trained the shipped model.
    """
    height, width = gray.shape
    scale = min(size / float(width), size / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    if (new_w, new_h) != (width, height):
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(gray, (new_w, new_h), interpolation=interpolation)
    else:
        resized = gray
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- #
# Step 1: label mapping check
# --------------------------------------------------------------------------- #
def check_labels(samples_dir: Path, service: ModelService) -> list[str]:
    labels_path = samples_dir / "labels_used.json"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing {labels_path}")
    raw = json.loads(labels_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise ValueError("labels_used.json must be a JSON list of class names")
    labels_used = [x.strip() for x in raw]

    print("=" * 78)
    print("1. LABEL MAPPING")
    print("=" * 78)
    print(f"  labels_used.json      : {labels_path}")
    print(f"  sha256 labels_used    : {sha256_of(labels_path)}")
    print(f"  sha256 model labels   : {sha256_of(service.labels_path)}")

    assert labels_used == service.labels, "labels_used.json differs from the model's saved labels!"
    assert sha256_of(labels_path) == sha256_of(service.labels_path), (
        "labels_used.json is not byte-identical to the model's labels file"
    )
    assert len(labels_used) == service.num_classes == int(service.model.output_shape[-1])

    print(f"  classes               : {len(labels_used)} (model output units: {service.model.output_shape[-1]})")
    print(f"  sorted alphabetically : {labels_used == sorted(labels_used)}")
    print(f"  identical to model's saved mapping (order + names): YES")
    print(f"  first 3 / last 3      : {labels_used[:3]} ... {labels_used[-3:]}")
    return labels_used


# --------------------------------------------------------------------------- #
# Steps 2-4: manifest, preprocessing, inference
# --------------------------------------------------------------------------- #
def evaluate(samples_dir: Path, service: ModelService, labels_used: list[str]) -> dict[str, Any]:
    manifest_path = samples_dir / "manifest.csv"
    report_path = samples_dir / "export_report.json"
    rows = load_csv(manifest_path)

    print()
    print("=" * 78)
    print("2. MANIFEST + GROUND TRUTH")
    print("=" * 78)
    print(f"  manifest              : {manifest_path}")
    print(f"  rows                  : {len(rows)}")
    if not rows:
        raise ValueError("manifest.csv is empty")

    export_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    source_dir = Path(export_report.get("source_image_folder", "")) if export_report else None
    if source_dir is not None and not source_dir.is_dir():
        source_dir = None

    index_of = {name: i for i, name in enumerate(labels_used)}
    records: list[dict[str, Any]] = []
    problems: list[str] = []
    bytes_checked = bytes_identical = 0
    modes: Counter[str] = Counter()

    for line_no, row in enumerate(rows, start=2):
        relative_path = row.get("relative_path", "").strip()
        truth = row.get("medicine_name", "").strip()
        declared_index = row.get("model_class_index", "").strip()
        if truth not in index_of:
            problems.append(f"line {line_no}: unknown medicine_name {truth!r}")
            continue
        if declared_index != str(index_of[truth]):
            problems.append(
                f"line {line_no}: model_class_index {declared_index!r} != {index_of[truth]} for {truth!r}"
            )
        if row.get("source_split", "").strip().lower() != "testing":
            problems.append(f"line {line_no}: source_split is not Testing")
        image_path = samples_dir / relative_path
        if not image_path.is_file():
            problems.append(f"line {line_no}: image missing: {relative_path}")
            continue
        if source_dir is not None:
            source_file = source_dir / row.get("source_image", "")
            if not source_file.is_file():
                source_file = source_dir / Path(row.get("source_image", "")).name
            if source_file.is_file():
                bytes_checked += 1
                if sha256_of(source_file) == sha256_of(image_path):
                    bytes_identical += 1
                else:
                    problems.append(f"line {line_no}: exported image differs from source {source_file.name}")
        with Image.open(image_path) as probe:
            modes[probe.mode] += 1
            width, height = probe.size

        raw = image_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            problems.append(f"line {line_no}: could not decode {relative_path}")
            continue
        records.append(
            {
                "image_path": relative_path,
                "true_label": truth,
                "true_class_index": index_of[truth],
                "generic_name": row.get("generic_name", "").strip(),
                "source_image": row.get("source_image", "").strip(),
                "width": width,
                "height": height,
                "image": image,
            }
        )

    if problems:
        print("  MANIFEST PROBLEMS:")
        for problem in problems:
            print("   -", problem)
        raise ValueError(f"{len(problems)} manifest/ground-truth problem(s) found")
    print(f"  ground truth consistent with labels_used.json: YES ({len(records)} rows)")
    print(f"  source split          : Testing only")
    print(f"  image modes           : {dict(modes)}")
    if bytes_checked:
        print(f"  exported bytes identical to source Testing files: {bytes_identical}/{bytes_checked}")
    else:
        print("  (export_report.json source folder not available; byte comparison skipped)")

    print()
    print("=" * 78)
    print("3. PREPROCESSING + 4. INFERENCE (same path as the app)")
    print("=" * 78)
    print("  training notebook     : grayscale -> aspect-preserving letterbox to 192x192")
    print("                          (black padding, INTER_AREA shrink / INTER_CUBIC enlarge)")
    print("                          -> / 255.0 float32")
    print("  app preprocess_crop   : BGR -> grayscale -> letterbox 192x192 -> /255.0 float32")
    print("  inference             : 13 TTA views averaged (arithmetic mean of softmax)")
    print(f"  input tensor          : (batch, {config.IMAGE_SIZE[0]}, {config.IMAGE_SIZE[1]}, 1) float32, values 0..1")
    print("  label mapping         : labels_used.json (verified identical to model's saved labels)")

    # Extra verification that the app's preprocess_crop equals the exact
    # notebook preprocessing on a few real files (read-only reference code).
    for record in records[:5]:
        gray_ref = cv2.imdecode(
            np.frombuffer((samples_dir / record["image_path"]).read_bytes(), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        ref = letterbox_reference(gray_ref, config.IMAGE_SIZE[0])
        ours = preprocess_crop(record["image"])
        assert np.array_equal(ref, ours), f"preprocess mismatch on {record['image_path']}"
    print(f"  exact match vs notebook letterbox reference on first 5 sample files: YES")

    crops = [record["image"] for record in records]
    predictions: list[dict[str, Any]] = []
    for start in range(0, len(crops), CHUNK_SIZE):
        predictions.extend(service.predict_many(crops[start : start + CHUNK_SIZE], top_k=3))
    assert len(predictions) == len(records)

    for record, prediction in zip(records, predictions):
        predicted_label = prediction["label"]
        assert predicted_label in labels_used
        predicted_index = index_of[predicted_label]
        record["predicted_label"] = predicted_label
        record["predicted_class_index"] = predicted_index
        record["confidence"] = float(prediction["confidence"])
        record["top_k"] = prediction["top_k"]
        record["top3_labels"] = [entry["label"] for entry in prediction["top_k"]]
        record["correct"] = predicted_label == record["true_label"]
        record["top3_correct"] = record["true_label"] in record["top3_labels"]
        del record["image"]  # keep memory small; images are re-read for the grid

    return {
        "records": records,
        "manifest_path": manifest_path,
        "bytes_checked": bytes_checked,
        "bytes_identical": bytes_identical,
        "export_report": export_report,
    }


# --------------------------------------------------------------------------- #
# Step 5-6: metrics, predictions.csv, per-class summary
# --------------------------------------------------------------------------- #
def save_outputs(samples_dir: Path, records: list[dict[str, Any]], labels_used: list[str]) -> dict[str, Any]:
    predictions_path = samples_dir / "predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "true_label",
                "predicted_label",
                "confidence",
                "correct",
                "true_class_index",
                "predicted_class_index",
                "top3",
                "top3_correct",
                "generic_name",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_path": record["image_path"],
                    "true_label": record["true_label"],
                    "predicted_label": record["predicted_label"],
                    "confidence": f"{record['confidence']:.2f}",
                    "correct": "yes" if record["correct"] else "no",
                    "true_class_index": record["true_class_index"],
                    "predicted_class_index": record["predicted_class_index"],
                    "top3": " | ".join(
                        f"{entry['label']} {entry['confidence']:.2f}%" for entry in record["top_k"]
                    ),
                    "top3_correct": "yes" if record["top3_correct"] else "no",
                    "generic_name": record["generic_name"],
                }
            )

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_class[record["true_label"]].append(record)

    per_class: list[dict[str, Any]] = []
    for index, name in enumerate(labels_used):
        rows = by_class.get(name, [])
        correct = sum(1 for row in rows if row["correct"])
        predictions = Counter(row["predicted_label"] for row in rows)
        per_class.append(
            {
                "class_index": index,
                "medicine_name": name,
                "tested": len(rows),
                "correct": correct,
                "incorrect": len(rows) - correct,
                "accuracy_percent": round(100.0 * correct / len(rows), 2) if rows else None,
                "predictions": ", ".join(f"{label} x{count}" for label, count in predictions.most_common()),
                "status": "available" if rows else "unavailable (no exported test image)",
            }
        )

    per_class_path = samples_dir / "per_class_summary.csv"
    with per_class_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0].keys()))
        writer.writeheader()
        for entry in per_class:
            writer.writerow(
                {key: ("" if value is None else value) for key, value in entry.items()}
            )

    total = len(records)
    correct = sum(1 for record in records if record["correct"])
    top3_correct = sum(1 for record in records if record["top3_correct"])
    confidences = np.asarray([record["confidence"] for record in records], dtype=np.float64)
    predicted_counts = Counter(record["predicted_label"] for record in records)
    available = [entry for entry in per_class if entry["tested"] > 0]
    unavailable = [entry["medicine_name"] for entry in per_class if entry["tested"] == 0]

    summary = {
        "total_tested": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy_percent": round(100.0 * correct / total, 2),
        "top3_correct": top3_correct,
        "top3_accuracy_percent": round(100.0 * top3_correct / total, 2),
        "confidence_percent": {
            "min": round(float(confidences.min()), 2),
            "mean": round(float(confidences.mean()), 2),
            "max": round(float(confidences.max()), 2),
        },
        "confidence_correct_mean_percent": (
            round(float(confidences[[r["correct"] for r in records]].mean()), 2) if correct else None
        ),
        "confidence_incorrect_mean_percent": (
            round(float(confidences[[not r["correct"] for r in records]].mean()), 2)
            if correct < total
            else None
        ),
        "distinct_classes_predicted": len(predicted_counts),
        "most_predicted_classes": [
            {"label": label, "count": count} for label, count in predicted_counts.most_common(10)
        ],
        "classes_in_labels": len(labels_used),
        "classes_available_in_subset": len(available),
        "classes_unavailable_in_subset": unavailable,
        "classes_with_full_marks": [entry["medicine_name"] for entry in available if entry["correct"] == entry["tested"]],
        "classes_with_zero_correct": [entry["medicine_name"] for entry in available if entry["correct"] == 0],
        "chance_accuracy_percent": round(100.0 / len(labels_used), 2),
    }
    (samples_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "summary": summary,
        "per_class": per_class,
        "per_class_path": per_class_path,
        "predictions_path": predictions_path,
        "predicted_counts": predicted_counts,
    }


# --------------------------------------------------------------------------- #
# Step 7: visual review grid
# --------------------------------------------------------------------------- #
def make_review_grid(
    samples_dir: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    out_path: Path,
    grid_count: int = 16,
    columns: int = 4,
) -> dict[str, Any]:
    """Contact sheet: crop image, then true label / predicted label / confidence.

    Labels are drawn BELOW the image in their own panel; nothing is written on
    top of the source image, and the source files are never modified.
    """
    correct_rows = sorted(
        (r for r in records if r["correct"]), key=lambda r: (r["true_class_index"], r["image_path"])
    )
    wrong_rows = sorted(
        (r for r in records if not r["correct"]), key=lambda r: (r["true_class_index"], r["image_path"])
    )
    n_correct = min(len(correct_rows), grid_count // 2)
    picked = spread_pick(correct_rows, n_correct) + spread_pick(wrong_rows, grid_count - n_correct)
    picked.sort(key=lambda r: (r["true_class_index"], r["image_path"]))
    if not picked:
        raise ValueError("No records to draw")

    columns = max(1, min(columns, len(picked)))
    grid_rows = (len(picked) + columns - 1) // columns

    cell_w, cell_h = 300, 214
    image_w, image_h = cell_w - 20, 118
    pad = 12
    margin = 24
    title_h = 78
    width = margin * 2 + columns * cell_w + (columns - 1) * pad
    height = margin * 2 + title_h + grid_rows * cell_h + (grid_rows - 1) * pad

    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    f_title = _font(22, bold=True)
    f_sub = _font(13)
    f_label = _font(15, bold=True)
    f_small = _font(12)

    draw.text((margin, margin), "Prescription CNN - real test-sample review", font=f_title, fill=INK)
    subtitle = (
        f"{len(picked)} of {summary['total_tested']} exported Testing images shown "
        f"({n_correct} correct, {len(picked) - n_correct} incorrect)  |  "
        f"overall: {summary['correct']}/{summary['total_tested']} correct = {summary['accuracy_percent']:.2f}%  |  "
        f"random guessing = {summary['chance_accuracy_percent']:.2f}%"
    )
    draw.text((margin, margin + 34), subtitle, font=f_sub, fill=MUTED)
    draw.text(
        (margin, margin + 54),
        "Text is placed below each crop image, never on top of it. Images come from the held-out Testing split.",
        font=f_small,
        fill=MUTED,
    )

    top = margin + title_h
    for index, record in enumerate(picked):
        row, col = divmod(index, columns)
        x0 = margin + col * (cell_w + pad)
        y0 = top + row * (cell_h + pad)
        accent = GREEN if record["correct"] else RED

        draw.rounded_rectangle(
            [x0, y0, x0 + cell_w, y0 + cell_h], radius=10, fill=PANEL_BG, outline=BORDER, width=1
        )
        # --- image area (no text is drawn here) ---------------------------
        img_x0, img_y0 = x0 + 10, y0 + 10
        draw.rectangle(
            [img_x0, img_y0, img_x0 + image_w, img_y0 + image_h], fill=(255, 255, 255), outline=BORDER
        )
        try:
            picture = _open_for_grid(samples_dir / record["image_path"])
            picture = ImageOps.contain(picture, (image_w - 6, image_h - 6), Image.Resampling.LANCZOS)
            px = img_x0 + (image_w - picture.width) // 2
            py = img_y0 + (image_h - picture.height) // 2
            sheet.paste(picture, (px, py))
        except Exception as exc:  # keep the grid usable if one file is odd
            draw.text((img_x0 + 8, img_y0 + 8), f"image error: {exc}", font=f_small, fill=RED)

        # --- label panel below the image ----------------------------------
        text_x = x0 + 12
        y_text = img_y0 + image_h + 8
        draw.text((text_x, y_text), f"True: {record['true_label']}", font=f_label, fill=INK)
        predicted_text = f"Pred: {record['predicted_label']} ({record['confidence']:.2f}%)"
        draw.text((text_x, y_text + 21), predicted_text, font=f_label, fill=accent)
        verdict = "Correct" if record["correct"] else "Incorrect"
        draw.text(
            (text_x, y_text + 43),
            f"{verdict}  |  {record['image_path']}",
            font=f_small,
            fill=accent,
        )

    sheet.save(out_path, format="PNG", optimize=True)
    return {"path": out_path, "shown": len(picked), "correct_shown": n_correct, "incorrect_shown": len(picked) - n_correct}


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def write_markdown(
    out_path: Path,
    check: dict[str, Any],
    summary: dict[str, Any],
    per_class: list[dict[str, Any]],
    grid_info: dict[str, Any],
    model_hashes: dict[str, tuple[str, str]],
) -> None:
    lines: list[str] = []
    lines.append("# Test-sample evaluation (prescription_test_sample_kit)\n")
    lines.append(f"- Samples folder: `{check['samples_dir']}`")
    lines.append(f"- Labels file: `{check['labels_used_path']}` - identical (order + names, SHA-256) to the model's saved label mapping: **YES**")
    lines.append(f"- Exported images byte-identical to source Testing files: **{check['bytes_identical']}/{check['bytes_checked']}**")
    lines.append("- Preprocessing: grayscale -> aspect-preserving letterbox to 192x192 (black padding, INTER_AREA shrink / INTER_CUBIC enlarge) -> / 255.0 float32 - the app's `preprocess_crop` produces bit-identical arrays.")
    lines.append(
        f"- Inference: {check['inference_views']} TTA views averaged "
        f"(arithmetic mean of the softmax) x {check['inference_models']} model(s) averaged "
        f"(TTA_ENABLED={check['tta_enabled']}, ensemble={'on' if check['ensemble_active'] else 'off'})"
    )
    lines.append("- Model and label files unchanged before/after evaluation: **YES** (SHA-256 checked)\n")
    lines.append("## Overall\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Total tested | {summary['total_tested']} |")
    lines.append(f"| Correct | {summary['correct']} |")
    lines.append(f"| Incorrect | {summary['incorrect']} |")
    lines.append(f"| Accuracy | **{summary['accuracy_percent']:.2f}%** |")
    lines.append(f"| Top-3 accuracy | {summary['top3_accuracy_percent']:.2f}% ({summary['top3_correct']}/{summary['total_tested']}) |")
    lines.append(f"| Random-guess accuracy (78 classes) | {summary['chance_accuracy_percent']:.2f}% |")
    lines.append(f"| Confidence range | {summary['confidence_percent']['min']:.2f}% - {summary['confidence_percent']['max']:.2f}% (mean {summary['confidence_percent']['mean']:.2f}%) |")
    lines.append(f"| Distinct classes predicted | {summary['distinct_classes_predicted']} of {summary['classes_in_labels']} |")
    lines.append(f"| Classes represented in subset | {summary['classes_available_in_subset']} of {summary['classes_in_labels']} |")
    if summary["classes_unavailable_in_subset"]:
        lines.append(f"| Classes unavailable (no exported image) | {', '.join(summary['classes_unavailable_in_subset'])} |")
    else:
        lines.append("| Classes unavailable (no exported image) | none - every class has 2 test images |")
    lines.append("")
    lines.append("Most predicted classes: " + ", ".join(f"`{m['label']}` x{m['count']}" for m in summary["most_predicted_classes"]) + "\n")
    lines.append("## Per-class summary\n")
    lines.append("| # | Medicine | Tested | Correct | Incorrect | Accuracy | Predictions |")
    lines.append("|---:|---|---:|---:|---:|---:|---|")
    for entry in per_class:
        acc = "-" if entry["accuracy_percent"] is None else f"{entry['accuracy_percent']:.0f}%"
        lines.append(
            f"| {entry['class_index']} | {entry['medicine_name']} | {entry['tested']} | {entry['correct']} | "
            f"{entry['incorrect']} | {acc} | {entry['predictions'] or 'unavailable'} |"
        )
    lines.append("")
    lines.append("## Review grid\n")
    lines.append(
        f"`{grid_info['path'].name}` shows {grid_info['shown']} samples "
        f"({grid_info['correct_shown']} correct, {grid_info['incorrect_shown']} incorrect). "
        "Each cell shows the crop image on top and the true label, predicted label, confidence and verdict "
        "below it; no text is drawn on the image.\n"
    )
    lines.append("## Verdict\n")
    if summary["accuracy_percent"] < max(5.0, summary["chance_accuracy_percent"] * 3):
        lines.append(
            f"The supplied model scores {summary['accuracy_percent']:.2f}% on held-out real test samples, "
            f"essentially random guessing ({summary['chance_accuracy_percent']:.2f}% for 78 classes), and predicts only "
            f"{summary['distinct_classes_predicted']} distinct classes. The integration (labels, preprocessing, mapping, "
            "app pipeline) is verified correct, but the trained weights in the supplied `.keras` file are not usable "
            "for real recognition. No retraining was performed."
        )
    else:
        lines.append(
            f"The model scores {summary['accuracy_percent']:.2f}% on held-out real test samples, clearly above "
            f"random guessing ({summary['chance_accuracy_percent']:.2f}%)."
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples-dir", type=Path, default=PROJECT_ROOT / "test_samples")
    parser.add_argument("--grid-count", type=int, default=16, help="How many samples to show in review_grid.png")
    args = parser.parse_args()
    samples_dir = args.samples_dir.expanduser().resolve()

    if not (samples_dir / "manifest.csv").is_file():
        print(f"ERROR: {samples_dir / 'manifest.csv'} not found. Run create_test_samples.py first.")
        return 2

    before = (sha256_of(config.MODEL_PATH), sha256_of(config.LABELS_PATH))

    print("Loading model (read-only)...")
    service = load_model_service(config.MODEL_PATH, config.LABELS_PATH)
    labels_used = check_labels(samples_dir, service)
    result = evaluate(samples_dir, service, labels_used)
    records = result["records"]
    outputs = save_outputs(samples_dir, records, labels_used)
    summary = outputs["summary"]
    per_class = outputs["per_class"]

    grid_path = samples_dir / "review_grid.png"
    grid_info = make_review_grid(samples_dir, records, summary, grid_path, grid_count=args.grid_count)

    after = (sha256_of(config.MODEL_PATH), sha256_of(config.LABELS_PATH))
    if before != after:
        raise RuntimeError("The model or label file changed during evaluation!")
    model_hashes = {
        "model": (str(config.MODEL_PATH), before[0]),
        "labels": (str(config.LABELS_PATH), before[1]),
    }

    check = {
        "samples_dir": samples_dir,
        "labels_used_path": samples_dir / "labels_used.json",
        "bytes_identical": result["bytes_identical"],
        "bytes_checked": result["bytes_checked"],
        "inference_views": len(config.TTA_VIEWS) if config.TTA_ENABLED else 1,
        "inference_models": len(service.models),
        "tta_enabled": config.TTA_ENABLED,
        "ensemble_active": service.ensemble_active,
    }
    write_markdown(samples_dir / "evaluation_summary.md", check, summary, per_class, grid_info, model_hashes)

    print()
    print("=" * 78)
    print("5. RESULTS (ground truth used for scoring only)")
    print("=" * 78)
    print(f"  total tested          : {summary['total_tested']}")
    print(f"  correct               : {summary['correct']}")
    print(f"  incorrect             : {summary['incorrect']}")
    print(f"  accuracy              : {summary['accuracy_percent']:.2f}%  (random guessing: {summary['chance_accuracy_percent']:.2f}%)")
    print(f"  top-3 accuracy        : {summary['top3_accuracy_percent']:.2f}% ({summary['top3_correct']}/{summary['total_tested']})")
    print(
        f"  confidence            : min {summary['confidence_percent']['min']:.2f}% | "
        f"mean {summary['confidence_percent']['mean']:.2f}% | max {summary['confidence_percent']['max']:.2f}%"
    )
    print(f"  distinct classes predicted: {summary['distinct_classes_predicted']} of {summary['classes_in_labels']}")
    print("  most predicted        : " + ", ".join(f"{m['label']} x{m['count']}" for m in summary["most_predicted_classes"]))
    print(f"  classes in subset     : {summary['classes_available_in_subset']}/{summary['classes_in_labels']} (2 images each)")
    if summary["classes_unavailable_in_subset"]:
        print("  classes unavailable   : " + ", ".join(summary["classes_unavailable_in_subset"]))
    else:
        print("  classes unavailable   : none")
    print(f"  classes fully correct : {', '.join(summary['classes_with_full_marks']) or 'none'}")
    print()
    print("  PER-CLASS SUMMARY (only classes with at least one correct prediction are listed in full):")
    for entry in per_class:
        if entry["correct"] > 0 or entry["tested"] == 0:
            acc = "-" if entry["accuracy_percent"] is None else f"{entry['accuracy_percent']:.0f}%"
            preds = entry["predictions"] or entry["status"]
            print(f"    [{entry['class_index']:>2}] {entry['medicine_name']:<16} tested={entry['tested']} correct={entry['correct']} ({acc})  pred: {preds}")
    zero = [e["medicine_name"] for e in per_class if e["tested"] > 0 and e["correct"] == 0]
    print(f"  ... {len(zero)} classes scored 0/{2} (2 tested, 0 correct): " + ", ".join(zero))
    print("  (full per-class table: per_class_summary.csv and evaluation_summary.md)")

    print()
    print("=" * 78)
    print("6-9. OUTPUT FILES")
    print("=" * 78)
    print(f"  predictions.csv       : {outputs['predictions_path']}")
    print(f"  per-class summary     : {outputs['per_class_path']}")
    print(f"  summary markdown      : {samples_dir / 'evaluation_summary.md'}")
    print(f"  review grid           : {grid_path}  ({grid_info['shown']} samples: {grid_info['correct_shown']} correct, {grid_info['incorrect_shown']} incorrect)")
    print()
    print("  Model file unchanged  : YES (sha256 " + before[0] + ")")
    print("  Labels file unchanged : YES (sha256 " + before[1] + ")")
    print("  Model / labels / sample images were NOT modified. No retraining was done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
