# Test-sample evaluation (prescription_test_sample_kit)

- Samples folder: `C:\Users\destr\OneDrive\文件\Default Project\prescription_recognition\test_samples`
- Labels file: `C:\Users\destr\OneDrive\文件\Default Project\prescription_recognition\test_samples\labels_used.json` - identical (order + names, SHA-256) to the model's saved label mapping: **YES**
- Exported images byte-identical to source Testing files: **156/156**
- Preprocessing: grayscale -> aspect-preserving letterbox to 192x192 (black padding, INTER_AREA shrink / INTER_CUBIC enlarge) -> / 255.0 float32 - the app's `preprocess_crop` produces bit-identical arrays.
- Inference: 13 TTA views averaged (arithmetic mean of the softmax) x 2 model(s) averaged (TTA_ENABLED=True, ensemble=on)
- Model and label files unchanged before/after evaluation: **YES** (SHA-256 checked)

## Overall

| Metric | Value |
|---|---|
| Total tested | 156 |
| Correct | 109 |
| Incorrect | 47 |
| Accuracy | **69.87%** |
| Top-3 accuracy | 82.05% (128/156) |
| Random-guess accuracy (78 classes) | 1.28% |
| Confidence range | 14.53% - 99.17% (mean 61.48%) |
| Distinct classes predicted | 72 of 78 |
| Classes represented in subset | 78 of 78 |
| Classes unavailable (no exported image) | none - every class has 2 test images |

Most predicted classes: `Maxpro` x5, `Rozith` x5, `Nizoder` x5, `Maxima` x5, `Amodis` x4, `Diflu` x4, `Ace` x3, `Aceta` x3, `Bacaid` x3, `Baclofen` x3

## Per-class summary

| # | Medicine | Tested | Correct | Incorrect | Accuracy | Predictions |
|---:|---|---:|---:|---:|---:|---|
| 0 | Ace | 2 | 2 | 0 | 100% | Ace x2 |
| 1 | Aceta | 2 | 2 | 0 | 100% | Aceta x2 |
| 2 | Alatrol | 2 | 1 | 1 | 50% | Alatrol x1, Amodis x1 |
| 3 | Amodis | 2 | 2 | 0 | 100% | Amodis x2 |
| 4 | Atrizin | 2 | 2 | 0 | 100% | Atrizin x2 |
| 5 | Axodin | 2 | 2 | 0 | 100% | Axodin x2 |
| 6 | Az | 2 | 1 | 1 | 50% | Diflu x1, Az x1 |
| 7 | Azithrocin | 2 | 2 | 0 | 100% | Azithrocin x2 |
| 8 | Azyth | 2 | 2 | 0 | 100% | Azyth x2 |
| 9 | Bacaid | 2 | 2 | 0 | 100% | Bacaid x2 |
| 10 | Backtone | 2 | 1 | 1 | 50% | Backtone x1, Baclofen x1 |
| 11 | Baclofen | 2 | 2 | 0 | 100% | Baclofen x2 |
| 12 | Baclon | 2 | 2 | 0 | 100% | Baclon x2 |
| 13 | Bacmax | 2 | 2 | 0 | 100% | Bacmax x2 |
| 14 | Beklo | 2 | 0 | 2 | 0% | Ace x1, Aceta x1 |
| 15 | Bicozin | 2 | 2 | 0 | 100% | Bicozin x2 |
| 16 | Canazole | 2 | 1 | 1 | 50% | Canazole x1, Maxpro x1 |
| 17 | Candinil | 2 | 2 | 0 | 100% | Candinil x2 |
| 18 | Cetisoft | 2 | 2 | 0 | 100% | Cetisoft x2 |
| 19 | Conaz | 2 | 2 | 0 | 100% | Conaz x2 |
| 20 | Dancel | 2 | 2 | 0 | 100% | Dancel x2 |
| 21 | Denixil | 2 | 2 | 0 | 100% | Denixil x2 |
| 22 | Diflu | 2 | 1 | 1 | 50% | Diflu x1, Rozith x1 |
| 23 | Dinafex | 2 | 0 | 2 | 0% | Disopan x1, Fixal x1 |
| 24 | Disopan | 2 | 1 | 1 | 50% | Bacmax x1, Disopan x1 |
| 25 | Esonix | 2 | 1 | 1 | 50% | Exium x1, Esonix x1 |
| 26 | Esoral | 2 | 1 | 1 | 50% | Fixal x1, Esoral x1 |
| 27 | Etizin | 2 | 2 | 0 | 100% | Etizin x2 |
| 28 | Exium | 2 | 1 | 1 | 50% | Exium x1, Nexum x1 |
| 29 | Fenadin | 2 | 0 | 2 | 0% | Disopan x1, Fexo x1 |
| 30 | Fexo | 2 | 1 | 1 | 50% | Fexo x1, Nexcap x1 |
| 31 | Fexofast | 2 | 2 | 0 | 100% | Fexofast x2 |
| 32 | Filmet | 2 | 2 | 0 | 100% | Filmet x2 |
| 33 | Fixal | 2 | 1 | 1 | 50% | Fixal x1, Fenadin x1 |
| 34 | Flamyd | 2 | 2 | 0 | 100% | Flamyd x2 |
| 35 | Flexibac | 2 | 0 | 2 | 0% | Flexilax x1, Trilock x1 |
| 36 | Flexilax | 2 | 2 | 0 | 100% | Flexilax x2 |
| 37 | Flugal | 2 | 2 | 0 | 100% | Flugal x2 |
| 38 | Ketocon | 2 | 2 | 0 | 100% | Ketocon x2 |
| 39 | Ketoral | 2 | 1 | 1 | 50% | Ketoral x1, Nizoder x1 |
| 40 | Ketotab | 2 | 2 | 0 | 100% | Ketotab x2 |
| 41 | Ketozol | 2 | 2 | 0 | 100% | Ketozol x2 |
| 42 | Leptic | 2 | 2 | 0 | 100% | Leptic x2 |
| 43 | Lucan-R | 2 | 2 | 0 | 100% | Lucan-R x2 |
| 44 | Lumona | 2 | 1 | 1 | 50% | Lumona x1, Nexum x1 |
| 45 | M-Kast | 2 | 2 | 0 | 100% | M-Kast x2 |
| 46 | Maxima | 2 | 2 | 0 | 100% | Maxima x2 |
| 47 | Maxpro | 2 | 1 | 1 | 50% | Napa Extend x1, Maxpro x1 |
| 48 | Metro | 2 | 2 | 0 | 100% | Metro x2 |
| 49 | Metsina | 2 | 1 | 1 | 50% | Maxima x1, Metsina x1 |
| 50 | Monas | 2 | 2 | 0 | 100% | Monas x2 |
| 51 | Montair | 2 | 1 | 1 | 50% | Montair x1, Maxpro x1 |
| 52 | Montene | 2 | 1 | 1 | 50% | Montene x1, Bacaid x1 |
| 53 | Montex | 2 | 1 | 1 | 50% | Metro x1, Montex x1 |
| 54 | Napa | 2 | 2 | 0 | 100% | Napa x2 |
| 55 | Napa Extend | 2 | 2 | 0 | 100% | Napa Extend x2 |
| 56 | Nexcap | 2 | 1 | 1 | 50% | Nexcap x1, Maxpro x1 |
| 57 | Nexum | 2 | 1 | 1 | 50% | Maxima x1, Nexum x1 |
| 58 | Nidazyl | 2 | 0 | 2 | 0% | Nizoder x2 |
| 59 | Nizoder | 2 | 2 | 0 | 100% | Nizoder x2 |
| 60 | Odmon | 2 | 1 | 1 | 50% | Monas x1, Odmon x1 |
| 61 | Omastin | 2 | 2 | 0 | 100% | Omastin x2 |
| 62 | Opton | 2 | 2 | 0 | 100% | Opton x2 |
| 63 | Progut | 2 | 1 | 1 | 50% | Progut x1, Flugal x1 |
| 64 | Provair | 2 | 1 | 1 | 50% | Vifas x1, Provair x1 |
| 65 | Renova | 2 | 0 | 2 | 0% | Maxpro x1, Fenadin x1 |
| 66 | Rhinil | 2 | 2 | 0 | 100% | Rhinil x2 |
| 67 | Ritch | 2 | 0 | 2 | 0% | Rozith x2 |
| 68 | Rivotril | 2 | 2 | 0 | 100% | Rivotril x2 |
| 69 | Romycin | 2 | 0 | 2 | 0% | Maxima x1, Omastin x1 |
| 70 | Rozith | 2 | 2 | 0 | 100% | Rozith x2 |
| 71 | Sergel | 2 | 1 | 1 | 50% | Sergel x1, Beklo x1 |
| 72 | Tamen | 2 | 1 | 1 | 50% | Tamen x1, Odmon x1 |
| 73 | Telfast | 2 | 2 | 0 | 100% | Telfast x2 |
| 74 | Tridosil | 2 | 1 | 1 | 50% | Tridosil x1, Trilock x1 |
| 75 | Trilock | 2 | 0 | 2 | 0% | Cetisoft x1, Ketocon x1 |
| 76 | Vifas | 2 | 0 | 2 | 0% | Diflu x2 |
| 77 | Zithrin | 2 | 1 | 1 | 50% | Zithrin x1, Amodis x1 |

## Review grid

`review_grid.png` shows 16 samples (8 correct, 8 incorrect). Each cell shows the crop image on top and the true label, predicted label, confidence and verdict below it; no text is drawn on the image.

## Verdict

The model scores 69.87% on held-out real test samples, clearly above random guessing (1.28%).
