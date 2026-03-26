# Diabetic Retinopathy Detection

This repository contains a retinal fundus image classifier for Diabetic Retinopathy (DR) severity grading and supporting classical computer vision analysis examples.

## Project structure

- `app.py` - minimal app / demo entrypoint
- `test.py` - quick test harness
- `requirements.txt` - Python dependencies
- `model/best_model_phase2.keras` - trained model (Keras)
- `Cvip-30-35 (1).pdf` - evaluation report used to extract metrics and visualizations
- Screenshots / figures included in repository:
  - `confusion_matrix (2).png`
  - `Screenshot 2026-03-19 084218.png`
  - `Screenshot 2026-03-19 084150.png`

## Description

The model performs 5-way classification on retinal fundus images with the following classes:

- `Mild`
- `Moderate`
- `No_DR` (no diabetic retinopathy)
- `Proliferate_DR`
- `Severe`

The repository also contains example classical CV visualizations (intensity histograms, brightness maps, edge detection and Grad-CAM overlays) used as model-interpretability aids.

## How to run

1. Create a virtual environment and install requirements:

```bash
pip install -r requirements.txt
```

2. Run the demo app or tests:

```bash
streamlit run app.py
# or
python test.py
```

## Evaluation & Metrics (from Cvip-30-35 (1).pdf)

The confusion matrix below was taken from the evaluation reported in `Cvip-30-35 (1).pdf` and from `confusion_matrix (2).png`. The raw confusion counts (rows = actual, columns = predicted) are:

- Actual `Mild`: [537, 32, 38, 0, 0] (support = 607)
- Actual `Moderate`: [92, 991, 57, 2, 2] (support = 1144)
- Actual `No_DR`: [1112, 1324, 2888, 16, 2] (support = 5342)
- Actual `Proliferate_DR`: [0, 6, 3, 336, 3] (support = 348)
- Actual `Severe`: [2, 21, 1, 1, 270] (support = 295)

Total samples = 7,736

- Overall accuracy = 5,022 / 7,736 = 64.9%

Per-class metrics (Precision / Recall / F1-score):

- `Mild` — Precision: 30.82% | Recall: 88.47% | F1: 45.67% (support 607)
- `Moderate` — Precision: 41.76% | Recall: 86.69% | F1: 56.37% (support 1144)
- `No_DR` — Precision: 96.70% | Recall: 54.06% | F1: 69.36% (support 5342)
- `Proliferate_DR` — Precision: 94.65% | Recall: 96.55% | F1: 95.60% (support 348)
- `Severe` — Precision: 97.47% | Recall: 91.53% | F1: 94.39% (support 295)

Macro averages: Precision 72.3% | Recall 83.5% | F1 72.3%

Notes:

- The model performs very well on `No_DR`, `Proliferate_DR`, and `Severe` in terms of precision, but recall for `No_DR` is relatively low — many `No_DR` images are confused with other classes in the dataset used for this evaluation.
- Class imbalance (large `No_DR` support) influences overall accuracy; consider weighted metrics or per-class monitoring for production systems.

## Classical CV analysis highlights (from screenshots)

- Retinal intensity distribution (one example):
  - Dark pixels (hemorrhages): 64.5%
  - Mid (normal tissue): 33.3%
  - Bright (exudates / optic disc): 2.3%
- Bright / dark pixel counts (example image): Bright (yellow) regions = 586 pixels; Dark (red) regions = 1,576 pixels
- Edge detection (Canny) example: edge density ≈ 15.0%

These CV features were used as interpretability overlays (brightness map, edge detections, Grad-CAM) shown below.

## Figures

Confusion matrix:

![alt text](image-2.png)

Classical CV analysis (intensity / brightness / edge):

![alt text](image-1.png)

Grad-CAM / overlay examples:

![alt text](image.png)

## Model

- Trained Keras model: `model/best_model_phase2.keras`
- The codebase contains the minimal entrypoints to load the model and run inference in `app.py` / `test.py`.

## Next steps / Suggestions

- Add a small evaluation script that reads `confusion_matrix (2).png` raw numbers and prints a classification report automatically.
- Add dataset details and exact train/val/test splits into the README for reproducibility.
- Consider recalibrating the model or applying class-weighting / oversampling to improve recall for `No_DR`.

---

If you'd like, I can also:

- add a small `evaluate.py` that computes the metrics from a saved confusion matrix CSV,
- or commit the README and run a quick smoke test to confirm `app.py` starts.
