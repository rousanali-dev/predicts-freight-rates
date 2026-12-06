# Decisions and findings

## Phase 1: exploratory data analysis

**Inputs and scope.** Read only the training and validation CSVs; raw files were not edited. The target column in the provided training file is named `posted_rate`. No model was trained and no cleaning was applied in this phase.

**Findings from the full CSVs:**

1. Training contains 48,000 rows and validation contains 12,000. Training dates run from 2025-01-01 through 2025-10-31; validation runs from 2025-11-01 through 2025-12-31. There are no overlapping dates, so subsequent validation should respect this chronological boundary.
2. The target is positive for every training row. Its median is $2,030.76, mean is $2,373.98, maximum is $25,533.00, and skewness is 1.902; the distribution is right-skewed with a long upper tail.
3. Distance has a strong linear association with the target in this sample (Pearson correlation 0.909). The distance median is 953.3 miles in training and 953.6 miles in validation.
4. Training has 4,014 distinct pickup-delivery lanes. Lane counts are low (the most frequent lanes have 39 rows), so lane-level statistics may be sparse.
5. Equipment categories are the same in both datasets. Their training median rates differ: Dry Van $1,953.04, Flatbed $2,076.81, and Reefer $2,196.67.
6. Validation contains eight pickup and eight delivery cities not seen in training: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, and San Diego. Unseen-category behavior will need to be handled by the modeling pipeline.
7. Missing values occur in `weight` (300 training, 165 validation) and `market_index` (374 training, 249 validation). Negative weights occur in 292 training rows and 145 validation rows; whether these are invalid records or sentinel values must be investigated before choosing a treatment.
8. `market_index` shifts between periods (mean 1.083 in training vs 0.927 in validation); the other checked numeric features are closer in mean. This is a material time-period drift signal, not evidence by itself of a cause.

**EDA artifacts.** `src/eda.py` regenerates ten labeled plots in `outputs/figures/`. They cover target shape, distance and market-index relationships, monthly and weekday patterns, equipment and frequent lanes, numeric distribution shift, daily row counts, and unseen-city support.

**Next-phase decisions.** Do not remove validation rows. Investigate negative weights and missingness before defining cleaning rules; fit any imputers/encoders on training data only. Keep the date boundary in mind for the later split design. The original assessment files were supplied at the repository root with hyphenated names rather than under `data/` with underscores. Byte-for-byte copies now live under the requested canonical names in `data/`; originals remain untouched. The EDA script defaults to the canonical copies.

## Phase 2: data quality

**Implementation.** `src/config.py` centralizes the canonical data paths and columns. `src/data_quality.py` writes `data/processed/train_clean.csv`, `data/processed/validation_clean.csv`, and the four-column `outputs/data_quality_log.csv`. The four requested raw inputs were copied byte-for-byte into `data/`; the originally supplied root-level files remain unchanged.

**Cleaning decisions and measured results:**

- Both files had zero duplicate rows and duplicate IDs. Training retained all 48,000 rows; validation retained all 12,000 rows in the original `load_id` order.
- Training had 300 missing weights and 292 non-positive weights; validation had 165 missing weights and 145 non-positive weights. Non-positive weights were treated as invalid, then missing/invalid weights were imputed with the positive training median (31,493.5 lb). Missing `market_index` values (374 training, 249 validation) were imputed with the training median (1.0558). These full-data processed files use training-only statistics; CV preprocessing is refit on each fold's training rows as described below.
- Training-derived 1.5×IQR fences were used to clip distance to [-1,092.29, 3,288.21] miles and weight to [9,210.5, 53,774.5] lb. This clipped 32 training and 4 validation distances, and 148 training and 33 validation weights. The lower distance bound is below zero and therefore does not change any positive distance.
- `posted_rate` had 260 values outside its training-only 1.5×IQR fences [-1,867.24, 6,449.54]. They remain unchanged: all labels are finite and positive, and the available data provides no evidence that high freight rates are corrupt. This is an explicit exception to feature clipping to avoid altering valid labels.
- Cities and equipment are trimmed and case-folded. No category alias map was inferred. The eight validation-only pickup and delivery cities are retained for downstream unknown-category handling.
- Invalid/missing dates, invalid coordinate ranges, and non-numeric feature values are detected; unsafe dates and invalid target labels stop processing rather than being silently invented. No such records occurred in this run.

**Verification.** Re-ran `python -m src.data_quality`; the cleaned outputs have the expected row counts and columns, no missing feature values, positive distance/weight, unchanged target labels, and validation IDs in the exact raw order. All four canonical raw copies compare byte-for-byte with the supplied originals. The issue log contains 89 audit records.

## Phase 3: time-based validation strategy

**Implementation.** `src/split.py` derives split boundaries from dates only. The final holdout spans the latest 61 calendar days of the training period, matching the 61-day validation horizon (2025-11-01 through 2025-12-31). CV folds use only data before that holdout. The timeline is saved to `outputs/figures/cv_folds_timeline.png`.

**Chosen split and measured ranges:**

- Development data: 2025-01-01 through 2025-08-31 (38,477 rows).
- Final holdout: fit on 2025-01-01 through 2025-08-31 (38,477 rows); evaluate on 2025-09-01 through 2025-10-31 (9,523 rows).
- Expanding-window CV fold 1: fit 2025-01-01 through 2025-03-01 (9,414 rows); evaluate 2025-03-02 through 2025-05-01 (9,866 rows).
- Expanding-window CV fold 2: fit 2025-01-01 through 2025-05-01 (19,280 rows); evaluate 2025-05-02 through 2025-07-01 (9,661 rows).
- Expanding-window CV fold 3: fit 2025-01-01 through 2025-07-01 (28,941 rows); evaluate 2025-07-02 through 2025-08-31 (9,536 rows).

Each validation window is 61 calendar days, and each fold trains strictly before its validation dates. The fold training windows expand over time; the final holdout is reserved for final model evaluation and is not part of CV/tuning. No random split is used. MAE will be the primary metric because the assessment does not specify one; RMSE and MAPE will also be reported (the target is positive).

**Verification.** `python -m src.split` printed the ranges/counts and generated the timeline. Assertions confirmed the holdout horizon, chronological separation, non-overlapping CV validation windows, and increasing training-window sizes. The splitter uses only dates to assign rows; feature/target-derived transformations must still be fit separately inside each training fold.

## Phase 4: baseline models

**Implementation.** `src/baselines.py` evaluates all three baselines on the same three expanding-window folds. For each fold it reloads the untouched raw rows and runs `clean_data` using only that fold's training rows to fit imputations and clipping limits. Lane medians and rate-per-mile medians are also fit on the fold's training rows only. The Ridge pipeline fits scaling and one-hot encoding inside each fold, ignores unseen categories, and uses numeric load features plus month/day-of-week. The final holdout was not used for baseline selection.

**Cross-validation results (mean ± sample standard deviation across three folds):**

| Baseline | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| Lane median (global fallback) | 262.529 ± 63.673 | 723.491 ± 60.152 | 11.880% ± 3.671% |
| Median rate-per-mile × distance | 239.553 ± 11.545 | 643.256 ± 57.491 | 11.601% ± 0.386% |
| Ridge with basic features | 171.925 ± 14.079 | 613.972 ± 48.089 | 10.873% ± 2.005% |

Ridge is the strongest of these baselines on all three reported CV mean metrics. It is a reference point, not yet the final model choice; model development and holdout evaluation remain for later phases. The evaluation metric was unspecified, so MAE remains primary, with RMSE and MAPE supplementary.

**Artifacts and verification.** Per-fold scores are in `outputs/baseline_metrics_by_fold.csv`; the aggregated table is in `outputs/model_comparison.csv`. The three baselines scored the same 9,866, 9,661, and 9,536 rows per fold. The exact raw targets were used for scoring; preprocessing and model encoders were fit within each fold.

## Phase 5: feature engineering

**Implementation.** `src/features.py` creates model-ready features from a fold-cleaned frame. The final-holdout audit produced 32 features from 38,477 training rows and transformed all 9,523 holdout rows. Features include calendar parts/cyclic terms, log/square-root/squared distance, haversine distance and road-to-geodesic ratio, lane key, equipment-by-distance-band interaction, and 5-degree origin/destination coordinate cells. The source has no region labels, so coordinate cells are used instead of inventing business-region assignments.

**Target aggregates and leakage safeguards.** Smoothed aggregates are fitted for lane, pickup, delivery, and equipment, with smoothing strength 20 and the fold-training global mean as prior/fallback. Training aggregates are leave-one-out, excluding each row's own target. `transform` accepts feature-only data and raises if `posted_rate` is present; validation-period target values are never passed to it. The audit confirmed target and `load_id` are absent from both feature matrices and all numeric features are finite. The same feature engineer must be newly fitted inside each CV fold.

**Target scale.** Training `posted_rate` skewness is 1.902; `log(posted_rate)` skewness is -0.491. Use a log-rate target for the initial modeling comparison and invert predictions with `exp`. This is a working decision based on the observed skew; Phase 6 must compare validation metrics on the original rate scale because MAE is the primary assessment metric.

**Verification.** `python -m src.features` generated the 32-feature holdout audit. A two-row synthetic check confirmed leave-one-out lane means exclude the row's own target, validation aggregates use only fitted training statistics, and target-bearing transform input is rejected. Pylance diagnostics and Python syntax validation passed.

## Phase 6: model comparison and diagnostics

**Search and selection.** Compared the three baselines with LightGBM models trained on either the raw or log-transformed target. The bounded search evaluated 8 LightGBM configurations across all 3 expanding-window folds (24 fits total), using MAE on the original rate scale as the primary selection metric. Ridge remained the overall CV winner, with mean MAE 171.925 (fold standard deviation 14.079). The best LightGBM variant used the raw target (CV MAE 365.299 ± 141.330); the log-target variant scored 401.365 ± 89.689. Both were substantially worse than Ridge, so the final model choice is `ridge_basic` and uses the raw `posted_rate` target. This supersedes the Phase 5 log-target preference as a final model choice; the log variant remains in the comparison.

| Model | CV MAE (mean ± std) | Holdout MAE | Holdout RMSE | Holdout MAPE |
| --- | ---: | ---: | ---: | ---: |
| Lane median | 262.529 ± 63.673 | 200.055 | 662.958 | 8.626% |
| Rate per mile | 239.553 ± 11.545 | 256.849 | 684.133 | 11.630% |
| Ridge basic | **171.925 ± 14.079** | **142.151** | **637.865** | **8.083%** |
| LightGBM, log target | 401.365 ± 89.689 | 430.666 | 832.874 | 21.565% |
| LightGBM, raw target | 365.299 ± 141.330 | 427.923 | 855.360 | 32.049% |

The final holdout is reported once after CV selection; it was not used for tuning. The CV-selected Ridge model had the lowest holdout MAE as well. Numeric sources of truth are `outputs/metrics.json` and `outputs/model_comparison.csv`.

**Diagnostics.** Ridge's largest segment MAEs on the final holdout were for loads over 2,500 miles (560 rows, $276.87), September 2025 (4,670 rows, $144.58), and lanes with 6–20 training loads (7,103 rows, $145.04). The LightGBM gain-importance output belongs to the best LightGBM development candidate, not the selected Ridge model; its leading features were distance, geodesic distance, equipment-distance band, log distance, and equipment target mean. Treat that list as LightGBM diagnostics only, not as an explanation of the selected model.

**Artifacts and verification.** `outputs/lightgbm_search.csv` contains the 8 configurations; `outputs/lightgbm_cv_by_fold.csv` contains all 24 fold scores. Feature importance and residual diagnostics are in `outputs/feature_importance.csv`, `outputs/residual_analysis.csv`, and their corresponding figures. The best LightGBM candidate is used in memory for feature-importance diagnostics but is not persisted because Ridge is the selected final model. Phase 7 fits and saves Ridge on all eligible training rows and generates the submission predictions. Artifact checks confirmed finite comparison metrics, the expected row counts and segment types, readable plots, and an available final model. `pip check` found no broken requirements.

## Phase 7: final model and validation submission

**Implementation.** `src/predict.py` cleans raw training and validation rows using training-fitted statistics, fits the CV-selected Ridge pipeline on all 48,000 labeled training rows, and maps its predictions to the supplied template by `load_id`. The submission preserves the template's column order and ID order. Raw inputs and the template are not modified.

**Outputs and verification.** Generated all 12,000 validation predictions in `validation_predictions.csv` and copied the file to `outputs/validation_predictions.csv`. Predictions are finite and positive; their range is $98.98–$6,578.65, with median $2,090.33 and mean $2,427.73. These are prediction-distribution checks only; validation labels are unavailable, so no additional score is reported. The full fitted Ridge pipeline is saved as `models/final_model.pkl`; its fitted scaler/encoder and feature-column metadata are saved as `models/feature_pipeline.pkl`. The standard-library submission contract test passed and verifies the exact template IDs/order, required columns, and finite positive predictions.

**Next step (completed in Phase 8).** Generate the separate December predictions and run the provided scorer; see the result below.

## Phase 8: December scenario and chart

**Feature handling.** The supplied December file contains 31 dates and only the fixed route, distance, equipment, weight, date, and blank prediction columns. The selected Ridge model also requires coordinates, `market_index`, and `quote_signal`. The December adapter derives origin/destination coordinates from training-only city medians and leaves the unavailable market/quote features missing for the existing training-fitted imputation to fill with training medians. This makes date the only changing scenario input and does not use validation labels or edit the raw December file.

**Outputs and verification.** `src/make_chart.py` loads the saved final Ridge model, writes completed rows to `outputs/december_predictions.csv`, and invokes the provided `score.py` unchanged. The scorer validated all 12,000 validation predictions and all 31 fixed December rows. It produced `scorer_results/candidate_december.png`, copied to `outputs/december_chart.png`. The chart image is readable; December predictions are finite and positive, ranging from $875.88 to $885.75 (median $880.81). The submission test now also checks the December scorer contract, chart existence, and preservation of the blank raw input.

## Phase 9: report, Loom script, and data layout

**Report and presentation.** `reports/build_report.py` creates `reports/report.docx` from the saved model metrics, data-quality log, residual/feature outputs, raw-data summaries, and generated figures. Model comparison numbers are read from `outputs/metrics.json`; the report distinguishes the labeled internal holdout from the unlabeled final validation submission and includes the required December chart. The assessment accepts a DOCX or PDF, so the DOCX is the submission report. `docs/loom_script.md` contains a timed script of approximately 295 spoken words and an on-screen checklist for the requested 2–3 minute walkthrough.

**Data layout.** Canonical raw and processed data remain under `data/`; the root `validation_predictions.csv` and its `outputs/` copy remain in the locations specified by the submission structure. Two byte-identical root aliases for the December input and validation template were removed after comparison with their canonical `data/` copies. The supplied scorer and all canonical raw files remain unchanged.

**Verification.** Rebuilt and reopened the DOCX, confirming 4 tables and 6 embedded figures, including the fixed December chart. The submission/December contract tests, Python syntax checks, and `pip check` passed.

## Phase 10: end-to-end pipeline

**Implementation.** `run_all.sh` invokes `python -m src.run_all`. The runner executes cleaning, EDA, split planning, the leakage audit, model comparison/search, final fitting and submission, December scoring/chart generation, and DOCX report building in dependency order. Baseline CV and holdout evaluation run inside `src.train`, avoiding duplicate baseline fits. The runner reads canonical inputs from `data/` and only rewrites generated files.

**Verification.** Ran `./run_all.sh` from the project directory successfully. The provided scorer validated the 12,000-row submission and 31-row December scenario; the report rebuilt at the end. The final submission contract tests, syntax checks, and dependency checks passed.

## Phase 11: exploratory notebook

**Implementation.** Added `notebooks/01_eda.ipynb` as an optional, descriptive entry point that imports the shared loaders, profile, and plotting functions from `src/eda.py`. It reads canonical raw inputs without modifying them, does not use validation labels, and displays the EDA and diagnostic figures already written under `outputs/figures/`. Added pinned `ipykernel==7.4.0` so the notebook can use the project environment; the notebook is not part of `run_all.sh`.

**Verification.** Parsed the notebook as nbformat 4 JSON, compiled and executed all four code cells in the project environment, and confirmed the expected figures were available. The submission contract tests passed and `pip check` reported no broken requirements.
