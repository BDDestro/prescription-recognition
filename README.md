# Doctor's Handwritten Prescription Recognition System

An academic, beginner-friendly Streamlit app that reads **manually cropped medicine names**
from a prescription photo with a trained Keras CNN, lets a human review/correct every
prediction, and produces a downloadable PDF report built with ReportLab.

> **Academic demonstration only.** Predictions come from a CNN trained on a small set of
> handwritten medicine names and can be wrong. The app never gives dosage, frequency,
> duration or treatment advice, and it never invents medicine names.

---

## 1. The CNN model now shipped with the app

The app's `model/prescription_cnn_model.keras` is the **run-9 model** trained in
`prescription_cnn_fresh/` on Kaggle (2× NVIDIA T4, 103 epochs, batch 16, 3,120 official
Training images + 220 audited external Training images). It is a fresh CNN built from random
initialisation; no weights from the earlier model were reused.

| File | SHA-256 |
|---|---|
| `prescription_cnn_model.keras` (run 9) | `89ccf1a6f4238978c4a67ad4a7cdb2653438c9a358002281b63eb48647acc6f5` |
| `prescription_cnn_model_run8.keras` (run 8) | `b5e8ae9aa30ffbb42f0f7cb0a93a827672662c3ec956733906972270e9399862` |
| `prescription_cnn_labels.json` | `0bcc61439b46fa907b195bace0d266dbc7833667c54a1db195561fa5e3589bf5` |

The labels file is unchanged and its content (78 names, alphabetical A→Z, `Ace` … `Zithrin`)
is identical to `prescription_cnn_fresh/prescription_cnn_output/labels.json` `class_names`.
`model/preprocessing_config.json` is a copy of the run-9 preprocessing config and documents
the exact input recipe used for training.

### Test-time augmentation (TTA) + 2-model ensemble – the inference-time accuracy boost

The shipped **model files are still our own run-8 and run-9 from-scratch CNNs** (same
SHA-256 as produced on Kaggle; nothing retrained, no pretrained weights). What changed is
*how they are applied*: each crop is evaluated on **13 views** (the original plus ±8 % shifts,
±8° rotations, ±8 % zooms and four ±3 % diagonal shifts, built on the 192×192 uint8 letterbox
canvas with `cv2.warpAffine`, black fill, then `/255.0`), and the softmax vectors are averaged –
first over the 13 views of each model, then over the two models.

Everything was selected on the **official Validation split only**; the official Testing split
was reported once, after the config was fixed:

| Step (validation-chosen) | Validation top-1 | Official Testing top-1 | Testing Top-3 |
|---|---|---|---|
| run 9, plain single pass | 73.97 % | 61.28 % (478/780) | 79.62 % |
| run 9 + 13-view TTA | 79.49 % | 67.56 % (527/780) | 83.21 % |
| **run 8 + run 9, both with 13-view TTA (shipped default)** | **81.54 %** | **70.64 % (551/780)** | **84.36 %** |

- The ensemble was chosen on Validation among **all 31 non-empty subsets** of the saved
  from-scratch runs (run 2, 6, 7, 8, 9): `run8+run9` had the best validation top-1 (81.54 %)
  and Top-3 (93.59 %). Study: `prescription_cnn_fresh/tta_study/`; the earlier view-set study
  that picked the 13 views (73.97 % → 79.49 % val) is in the same folder.
- Through the app's own pipeline (`scripts/check_model.py`) the shipped ensemble scores
  **70.51 % (550/780) top-1, 84.23 % top-3**; the 1-image difference from 551/780 is the
  grayscale decode path (`IMREAD_COLOR` → `BGR2GRAY` in the app vs `IMREAD_GRAYSCALE` in the
  study). Macro precision 0.7418, macro recall 0.7064, macro F1 0.7013; 78/78 classes
  predicted, no zero-recall class, most predicted `Maxpro` 25 images (3.21 %).
- Cost: 13 views × 2 models per crop (batched; well under 0.5 s on CPU).
  `config.py`: `TTA_ENABLED = False` and/or `ENSEMBLE_ENABLED = False` returns the plain
  single-pass run-9 prediction exactly.
- Files: `model/prescription_cnn_model.keras` (run 9, SHA `89ccf1a6…`),
  `model/prescription_cnn_model_run8.keras` (run 8, SHA `b5e8ae9a…`, same 4-block CNN and
  label order). Run 8's `labels.json` is identical to run 9's, so one labels file serves both.
- Full study: `prescription_cnn_fresh/tta_study/` and the "Test-time augmentation" +
  "Ensemble" sections in `prescription_cnn_fresh/README.md`.

### Measured performance of the shipped model

| Check | Result |
|---|---|
| Model | `prescription_word_cnn`, input `(192, 192, 1)`, output `(None, 78)`, 475,118 parameters each |
| Training / validation / test split used | official splits only; test split never used for training, validation or model selection |
| Inference | plain single pass on the training recipe, then arithmetic mean of 13 TTA views and 2 models (see above) |
| Official Testing split, 780 images, via the app's own pipeline (`scripts/check_model.py --dataset-root ...`), TTA + ensemble | **70.51 %** (550 / 780) top-1, **84.23 %** top-3; random guessing 1.28 % |
| Same split in the selection study (ensemble + TTA) | **70.64 %** (551 / 780) top-1, 84.36 % top-3, macro F1 0.7013 |
| Same split, TTA only / plain (for comparison) | 67.56 % / 61.28 % top-1, 83.21 % / 79.62 % top-3 |
| Validation split, ensemble+TTA / run-9 TTA / plain | **81.54 %** / 79.49 % / 73.97 % |
| Notebook evaluation of run 9 alone on the untouched official Testing split (no TTA) | 61.28 % (478 / 780) top-1, 79.62 % top-3, macro F1 0.6084 |
| Predicted classes on the test set | **78 of 78** (never collapsed; most frequent `Maxpro` 24–25 images ≈ 3.2 %) |
| Confidence on the test set | mean 58.63 %; correct predictions 66.67 %, wrong predictions 39.42 % |
| App health probe (10 very different synthetic images) | input sensitivity `0.494` (needs ≥ 0.01), peak confidence `100 %` (needs ≥ 20 %) → **PASS** |

### Test-sample kit verification (held-out real images, the "web test")

The `prescription_test_sample_kit` exporter (`create_test_samples.py --per-class 2 --seed 42`)
exported **156 real images from the held-out Testing split** (2 per medicine class, all 78
classes represented) into `test_samples/`. `scripts/evaluate_test_samples.py` re-ran them
through the same `preprocess_crop` + `ModelService.predict_many` path the Streamlit app uses:

| Check | Result |
|---|---|
| `labels_used.json` vs model's saved label mapping | identical names and order (same SHA-256, 78 classes = 78 output units) |
| Exported images vs original Testing files | byte-identical, 156/156 |
| Preprocessing | `preprocess_crop` matches the run-9 notebook letterbox: grayscale → aspect-preserving resize to 192×192 on a black canvas → `/ 255.0` float32, bit-for-bit on the checked sample files |
| Inference | 13 TTA views × 2-model ensemble averaged (same code path the app uses) |
| Total / correct / incorrect | 156 / **109** / 47 |
| Accuracy | **69.87 %** (random guessing: 1.28 %); without TTA the run-9 model scored 60.90 % (95/156) |
| Top-3 accuracy | **82.05 %** (128 / 156); without TTA 77.56 % (121/156) |
| Classes predicted | **72 of 78** |
| Confidence | 14.53 % – 99.17 % (mean 61.48 %); correct mean 68.84 %, wrong mean 44.41 % |
| Classes with both samples correct | 41 classes (2/2); 10 classes 0/2; 27 classes 1/2 |

Before this update the app served the old `prescription_cnn_model.keras`
(`9c4bcfe1…`, 128×128, 146,638 parameters) and scored **1.92 %** (3/156) on the same kit,
predicting only 2 of 78 classes. That old file was sealed-before-training / collapsed; it was
replaced in `model/` and the preprocessing code was switched from 128×128 NEAREST resize to the
run-9 letterbox recipe. The original problematic file is no longer in `model/`; the
`MODEL_PATH` / `LABELS_PATH` environment variables can still point the app at any other model.

Outputs in `test_samples/`: `predictions.csv` (image path, true label, predicted label,
confidence, correct, top-3), `per_class_summary.csv`, `evaluation_summary.md`,
`evaluation_summary.json` and `review_grid.png` (16 samples: crop image with true label,
prediction, confidence and verdict written below each image — never on top of it).

---

## 2. Features

- **Step 1 – Upload** a prescription photo (PNG, JPG, JPEG, WEBP, BMP; max 10 MB). Large
  phone photos are scaled to max 1600 px on the long side for speed. Images stay in memory
  for the browser session and are never written to disk by the app.
- **Step 2 – Preview + OpenCV enhancement** (optional, on by default): grayscale →
  non-local-means denoise → CLAHE contrast. Shown side by side with the original; meant for
  human readability only. The original pixels are never changed.
- **Crop one medicine name at a time** by dragging a rectangle on the crop canvas (works
  offline, no CDN). The box can also be typed as pixel coordinates in an expander – handy on
  touch screens. Even if you pick the *Enhanced image* view, the crop is always cut from the
  **original** image, so the CNN sees the same kind of pixels as in training.
- **Step 3 – CNN prediction** with confidence (%) and top-3 alternatives, using the exact
  run-9 training recipe: BGR → grayscale → aspect-preserving letterbox to 192×192 on a black
  canvas → `/ 255.0` float32, then `model(batch, training=False)`. `preprocess_crop` mirrors
  the training notebook's `preprocess_image` (INTER_AREA when shrinking, INTER_CUBIC when
  enlarging, no stretch, no CLAHE/denoising on the model input).
  The final probabilities are the **mean of 13 TTA views of both models** (run 8 + run 9;
  see section 1); set `TTA_ENABLED = False` / `ENSEMBLE_ENABLED = False` in `config.py` to get
  the plain single-pass run-9 prediction.
- **Step 3 – Human review**: each crop card shows the crop, prediction, confidence band
  (low < 50 %, medium < 80 %, high ≥ 80 %), every predicted top-3, a dropdown with the 78
  classes, an optional free-text override and a Remove button. Nothing is auto-saved as
  ground truth.
- **Step 4 – PDF report** (ReportLab, built in memory): original + enhanced images, each
  crop with its CNN prediction, confidence, top-3, final name, whether it was manually
  corrected, summary statistics, reviewer notes, disclaimer and – if applicable – the model
  warning. The report is **not** built automatically: click **Generate PDF Report** to
  prepare it, then click the separate **Download PDF** button (which saves the prepared file
  without rerunning the app, `on_click="ignore"`). After a report has been generated it is
  rebuilt if a final medicine name, the reviewer notes or the enhanced-image state changes,
  and dropped if the medicine list itself changes.
- Predicting a medicine only runs the CNN and adds the crop to the medicine list. It never
  builds or downloads a PDF.
- The trained model file is opened **read-only**; loading or predicting never modifies it.

---

## 3. Project structure

```
prescription_recognition/
├── app.py                      # Streamlit user interface (upload → crop → review → PDF)
├── config.py                   # All settings: paths, image size, thresholds, enhancement defaults
├── requirements.txt
├── setup.ps1 / run.ps1         # One-click helper scripts for Windows
├── .streamlit/config.toml      # 10 MB upload limit, no email prompt, no usage stats
├── model/
│   ├── prescription_cnn_model.keras     # run-9 CNN, 192x192x1 (read-only use)
│   ├── prescription_cnn_model_run8.keras # run-8 CNN, same architecture (ensemble partner)
│   ├── prescription_cnn_labels.json     # 78 medicine names in training order
│   └── preprocessing_config.json        # run-9 preprocessing recipe (reference)
├── core/
│   ├── labels.py               # Load + validate the label JSON
│   ├── enhancement.py          # OpenCV decode / resize limit / denoise + CLAHE / encode
│   ├── cropping.py             # Normalised drag box → pixel box → crop copy
│   ├── model_service.py        # Load Keras model(s) once, TTA + ensemble predict, top-3, health check
│   ├── review.py               # Correction logic, confidence bands, summary statistics
│   ├── report.py               # ReportLab PDF generation
│   └── crop_widget.py          # Python wrapper for the drag-crop component
├── components/crop_canvas/     # Offline drag-to-crop widget (index.html, style.css, script.js)
├── scripts/
│   ├── check_model.py             # Read-only model inspection, health probe, optional full test-set evaluation
│   └── evaluate_test_samples.py   # Test-sample-kit evaluation -> predictions.csv, per-class summary, review grid
├── test_samples/               # 156 held-out Testing images (2/class) + manifest + evaluation outputs
└── tests/                      # 50 pytest tests (data helpers, model service, PDF, full app flow)
```

**How the files map to the project tasks**

| Task | Where |
|---|---|
| Streamlit interface | `app.py`, `core/crop_widget.py`, `components/crop_canvas/` |
| Prescription image upload + validation | `app.py` (`load_upload`), `core/enhancement.py` (`decode_image`) |
| OpenCV enhancement preserving handwriting | `core/enhancement.py` (`enhance_image`) |
| Manual crop of medicine names | `components/crop_canvas/script.js`, `core/cropping.py`, `app.py` (`render_crop_step`) |
| CNN prediction + confidence | `core/model_service.py` (`ModelService.predict`) |
| Manual correction | `core/review.py`, `app.py` (`render_item`, `collect_reviewed_items`) |
| Printable / downloadable PDF | `core/report.py` (`build_report_pdf`) |

---

## 4. Setup and run (Windows, PowerShell)

Tested with **Python 3.14.6**, TensorFlow 2.22.0, Keras 3.16.0, Streamlit 1.68.0,
OpenCV 5.1.0.95 (headless), ReportLab 5.1.3, Pillow 13.0.0, NumPy 2.5.5.

### Quick start (a virtual environment is already included)

Open PowerShell in this folder and run:

```powershell
cd "C:\Users\destr\OneDrive\文件\Default Project\prescription_recognition"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

or simply:

```powershell
.\run.ps1
```

Streamlit prints a local URL (normally <http://localhost:8501>) and opens it in your
browser. Press `Ctrl+C` in the terminal to stop the app.

> If PowerShell blocks the scripts because of the execution policy, either run
> `powershell -ExecutionPolicy Bypass -File .\run.ps1` or use the direct
> `.\.venv\Scripts\python.exe -m streamlit run app.py` command above.

### Fresh setup on this or another PC

```powershell
cd prescription_recognition
.\setup.ps1
```

`setup.ps1` creates `.venv`, installs `requirements.txt` and checks that both model files
exist. Manual equivalent:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first page load takes a few extra seconds because TensorFlow and the CNN are loaded
once per server process.

---

## 5. Using the app

1. **Upload a prescription image.** You will see the original and the OpenCV enhanced
   version. Toggle *Enhance image for readability* in the sidebar or adjust the CLAHE clip
   limit / denoise strength if you want; the sliders only change the preview, never the
   pixels used for prediction.
2. **Draw a box around ONE medicine name** on the crop canvas (or expand *Crop without
   dragging* and type pixel coordinates, then click *Use these coordinates*). A preview of
   the crop cut from the original image appears. Click **Predict & add to medicine list**.
   Repeat for every medicine name. The selection is cleared after each prediction; use
   *Clear selection* to discard a box.
3. **Review each entry.** Check the crop against the prescription. If the CNN is wrong,
   choose the correct name from the dropdown or type any other name in the optional text
   box. The status line immediately tells you whether the entry is confirmed or manually
   corrected. Remove entries you do not want.
4. **Generate the PDF.** Add optional reviewer notes, click **Generate PDF Report** to
   prepare it, then click **Download PDF** to save it. Predicting a medicine never builds or
   downloads a report. Every PDF includes the original and enhanced images, each crop,
   prediction, confidence, top-3 alternatives, final name, correction status and the
   disclaimer. If you change a name, a reviewer note or the enhanced-image setting after
   generating, the prepared report is rebuilt so the download matches the screen.

The sidebar's **Start over** button clears the uploaded page, the crop selection and the
medicine list.

Everything (images, crops, predictions, report) lives only in the current browser session.

---

## 6. Command-line tools

Run all commands from the `prescription_recognition` folder with the project Python.

```powershell
# Quick model inspection + health probe (read-only, no dataset needed)
.\.venv\Scripts\python.exe scripts\check_model.py

# Also evaluate on the labelled testing split of your dataset
.\.venv\Scripts\python.exe scripts\check_model.py --dataset-root "C:\Users\destr\Downloads\Doctor’s Handwritten Prescription BD dataset"

# Evaluate the exported test-sample kit folder (manifest.csv used as ground truth only)
.\.venv\Scripts\python.exe scripts\evaluate_test_samples.py --samples-dir test_samples --grid-count 16
```

`check_model.py` and `evaluate_test_samples.py` never train, save or edit the model, and the
ground-truth columns are only used after inference for scoring. The dataset path above
contains a typographic apostrophe (`’`); quoting the path avoids problems.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

57 tests, all passing at the time of writing:

- `tests/test_labels.py` – label file formats, count/sorted-order checks, friendly errors.
- `tests/test_enhancement.py` – OpenCV decode/encode, size limiting, enhancement increases
  contrast while keeping strokes darker than paper and never modifying the input array.
- `tests/test_cropping.py` – normalised ↔ pixel conversion, clamping, exact crop copy.
- `tests/test_review.py` – effective final name, corrected flag, confidence bands, summary,
  medicine-list and report fingerprints (names, notes and report inputs change them).
- `tests/test_report.py` – PDF validity, embedded text (names, confidence, correction status,
  notes, warning, disclaimer), empty report, missing crop image.
- `tests/test_model_service.py` – preprocessing bit-identical to the run-9 training pipeline
  (grayscale → letterbox 192×192 → `/255.0` float32), TTA view construction (view 0 is the
  plain input, warp keeps the black fill and `/255` scaling, disabled TTA gives the plain
  single pass, chunked batch equals single prediction), 2-model ensemble (both models loaded,
  prediction = mean of both models' view-averaged softmax), softmax
  handling, real model loading, top-3 structure, batch = single, model/label files unchanged
  (SHA-256) after load + predict + health check, friendly errors for missing model / wrong
  label count.
- `tests/test_app.py` – Streamlit `AppTest` end-to-end: fresh start + honest health status,
  pixel-coordinate crop → prediction (crop verified to come from the original image even when
  the enhanced view is selected) → manual correction via dropdown and free text → metrics →
  explicit **Generate PDF Report** → separate **Download PDF** (`on_click="ignore"`) → remove
  → start over, tiny-box warning, enhancement toggle, upload error. Dedicated gating tests
  prove that predicting never builds a PDF or offers a download, that preparation needs an
  explicit click, that the download is a separate click, and that a prepared report is
  rebuilt when a name or note changes and dropped when the medicine list changes.

The drag-crop JavaScript cannot run inside `AppTest`, so it was verified separately in a real
browser: upload → side-by-side preview → drag selection → prediction → manual correction →
notes → PDF download (2 pages, 3 embedded images, all expected text), plus *Clear selection*
and the enhanced crop view.

---

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| `Model file not found` / `Labels file not found` | Make sure `model/prescription_cnn_model.keras` and `model/prescription_cnn_labels.json` exist, or set `MODEL_PATH` / `LABELS_PATH`. |
| `The model expects input shape ...` | The `.keras` file is not a 192×192×1 grayscale model. Use the shipped run-9 model (or another model with the same 192×192×1 input and 78 outputs). |
| `... names but the model outputs 78` | The labels JSON does not match the model's output layer. |
| Red *Model health warning* banner | Only appears if the loaded model fails the synthetic probe (e.g. a different `.keras` file was pointed to via `MODEL_PATH`). The shipped run-9 model passes the probe. |
| TensorFlow prints oneDNN / absl / warning lines in the terminal | Harmless TensorFlow log messages. |
| PowerShell shows a long red `CategoryInfo ... NativeCommandError` around normal output | PowerShell treats TensorFlow's stderr log lines as errors; the app itself is fine. |
| Port 8501 already in use | `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502` |
| `run.ps1` / `setup.ps1` cannot be loaded | Use `powershell -ExecutionPolicy Bypass -File .\run.ps1` or the direct command in section 4. |
| `pip install` prints an encoding error at the very end | This happened once in a console with a non-UTF-8 code page although all packages were installed; run `pip check` and start the app. Setting `$env:PYTHONIOENCODING = "utf-8"` avoids it. |
| OpenCV fails to read a path containing `’` or other non-ASCII characters | Python code in this project always reads bytes + `cv2.imdecode` for user files; the diagnostic script does the same. Avoid `cv2.imread` with such paths in your own scripts. |

---

## 8. Limitations and responsible use

- The CNN classifies **single, manually cropped words** only. It is not OCR, not a full-page
  reader, and it does not detect or parse text, dosage or frequency.
- Confidence is a raw softmax output, not a calibrated medical probability.
- Only the 78 medicine names in `prescription_cnn_labels.json` can be predicted. Free-text
  corrections are whatever the reviewer types; the report marks them as manually corrected.
- A qualified person must verify every name against the original prescription.
- The shipped run-9 + run-8 ensemble with 13-view TTA scores **70.51 % top-1 / 84.23 % top-3**
  on the official 780-image Testing split (**69.87 % / 82.05 %** on the 156-image web test
  kit). Run 9 alone without TTA scores 61.28 % / 79.62 %. It is still wrong on roughly 3 of 10
  unseen images — it is an academic classifier, not a clinical tool. Details and the
  measured evidence are in section 1 and in `prescription_cnn_fresh/README.md`.
