# Freight Rate Prediction Challenge

Project application url: https://predicts-freight-rates.streamlit.app/

See `freight-rate-ml-assessment-1-.pdf` for the assessment instructions.

## Setup and full run

From the repository root, create and activate the project environment, install
the pinned dependencies, and run the complete pipeline:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` performs data cleaning, EDA, chronological split planning, the
feature leakage audit, baseline/LightGBM comparison, final Ridge fitting,
validation prediction, December prediction and scoring, and DOCX report
generation. The canonical raw inputs in `data/` are read-only.

## Output map

| Path | Contents |
| --- | --- |
| `data/processed/train_clean.csv`, `data/processed/validation_clean.csv` | Cleaned data produced by the pipeline |
| `validation_predictions.csv` | Required final submission (`load_id,predicted_rate`) |
| `outputs/validation_predictions.csv` | Copy of the final submission |
| `outputs/metrics.json` | Authoritative model-selection and holdout metrics |
| `outputs/model_comparison.csv` | Baselines and LightGBM comparison |
| `outputs/baseline_metrics_by_fold.csv`, `outputs/lightgbm_cv_by_fold.csv`, `outputs/lightgbm_search.csv` | Per-fold scores and bounded-search results |
| `outputs/data_quality_log.csv` | Detected issues, counts, and fixes |
| `outputs/feature_importance.csv`, `outputs/residual_analysis.csv` | Candidate feature importance and selected-model residual segments |
| `outputs/figures/` | EDA, split timeline, feature-importance, and residual figures |
| `notebooks/01_eda.ipynb` | Optional exploration-only notebook; shared analysis logic remains in `src/eda.py` |
| `outputs/december_predictions.csv` | Completed fixed-scenario December predictions |
| `outputs/december_chart.png` | Copy of the scorer-generated December chart |
| `models/final_model.pkl`, `models/feature_pipeline.pkl` | Final Ridge pipeline and fitted preprocessing |
| `reports/report.docx` | Assessment report, including the split approach and December chart |
| `docs/decisions.md`, `docs/loom_script.md` | Decision log and timed presentation script/checklist |

## Individual commands

Run these from the activated environment at the repository root:

```bash
python -m src.predict
python -m src.make_chart
python -m reports.build_report
python -m unittest discover -s tests -p "test_submission.py"
```

`src.predict` fits Ridge on all labeled training rows and writes the submission
in the template's ID order. `src.make_chart` completes the December scenario
file and invokes the provided `score.py` without modifying it. Do not pass the
blank raw December template directly to the scorer.

## Streamlit UI

Launch the freight-rate estimator from the project root after installing the
requirements:

```bash
cd ui
streamlit run app.py
```

Running from `ui/` loads the UI theme in `ui/.streamlit/config.toml`. The app
supports single-load estimates and batch CSV predictions; download the CSV
template from the Batch CSV tab for the required input columns.

The optional `notebooks/01_eda.ipynb` can be opened in Jupyter or VS Code after
installing the pinned dependencies and selecting the project environment's
Python kernel. It is not required by, or invoked from, the production pipeline.

## Submission

- An accessible repository with code, pinned dependencies, and run instructions
- `validation_predictions.csv` with exactly `load_id,predicted_rate`
- `reports/report.docx` (the assessment accepts a DOCX or PDF)
- A 2–3 minute Loom recording with camera on; add its URL to the submission
