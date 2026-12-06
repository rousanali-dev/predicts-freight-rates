# Loom walkthrough script

**Target length:** 2 minutes 30 seconds. Keep the camera on and share the repository and generated outputs while speaking.

## Timed script

### 0:00–0:20 — Objective and data

“This project predicts freight rates from the supplied load features. There are 48,000 labeled loads from January through October 2025 and 12,000 unlabeled November–December loads for the final submission. I kept the raw source files unchanged under `data/`.”

### 0:20–0:50 — Exploration and data quality

“The target is right-skewed, and distance has a strong relationship with posted rate. I also found market-index drift between training and validation, missing values, and non-positive weights. The cleaning pipeline treats invalid weights as missing and learns imputations and clipping limits from training data. Valid target outliers are retained rather than clipped.”

### 0:50–1:20 — Validation design

“Because the data are time ordered, I avoided a random split. I used three expanding-window cross-validation folds, each with a 61-day evaluation window, then kept September and October as a separate final holdout. Every fold fits preprocessing only on its training window, so future labels do not leak into validation.”

### 1:20–1:55 — Model choice

“I compared lane-median and rate-per-mile baselines, Ridge, and a bounded LightGBM search with raw and log targets. Ridge had the lowest cross-validation MAE: about 172 dollars, with a fold standard deviation of about 14 dollars. Its final holdout MAE was about 142 dollars. LightGBM was materially worse, so I selected the simpler Ridge model based on CV MAE, not the holdout.”

### 1:55–2:20 — Code and outputs

“The main logic is in `src/`: data quality, chronological splitting, baseline evaluation, model training, and prediction. `src/predict.py` refits Ridge on all labeled training rows and writes the submission in template order. The submission test checks IDs, columns, and positive finite predictions.”

### 2:20–2:35 — December chart and close

“For the fixed December scenario, I use training-only city-coordinate medians and training-fitted medians for unavailable market and quote inputs. `src/make_chart.py` creates the 31 predictions and runs the provided scorer, which validates the submission and produces the December chart. The final validation targets are unavailable, so I’m not claiming a score for that file.”

## On-screen checklist

- [ ] Camera on; show repository root and the `data/`, `src/`, `outputs/`, and `reports/` folders.
- [ ] Show `outputs/figures/target_distribution.png` and `outputs/figures/numeric_feature_drift.png`.
- [ ] Show `src/split.py` and `outputs/figures/cv_folds_timeline.png`.
- [ ] Show `outputs/model_comparison.csv` and the selected Ridge row.
- [ ] Show `src/predict.py`, `validation_predictions.csv`, and the passing submission test.
- [ ] Show `src/make_chart.py` and `outputs/december_chart.png`.
- [ ] Keep the distinction clear: the September–October holdout is labeled internal evaluation; the final November–December submission has no labels.
- [ ] After recording, add the Loom URL to the project README or submission notes.
