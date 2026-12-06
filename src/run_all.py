"""Run the complete freight-rate project pipeline in dependency order."""

from __future__ import annotations

from src.config import OUTPUTS_DIR, TRAIN_PATH, VALIDATION_PATH
from src.data_quality import run_data_quality
from src.eda import create_figures, load_inputs, print_profile
from src.features import run_feature_audit
from src.make_chart import run_december_chart
from src.predict import run_prediction
from src.split import run_split
from src.train import run_training
from reports.build_report import build_report


def run_all() -> None:
    """Generate all project outputs while leaving canonical raw inputs unchanged."""
    print("[1/8] Cleaning data and writing processed CSVs.", flush=True)
    run_data_quality()

    print("[2/8] Creating exploratory analysis figures.", flush=True)
    train, validation = load_inputs(TRAIN_PATH, VALIDATION_PATH)
    print_profile(train, validation)
    create_figures(train, validation, OUTPUTS_DIR / "figures")

    print("[3/8] Building chronological split and timeline.", flush=True)
    run_split()

    print("[4/8] Auditing leakage-safe feature engineering.", flush=True)
    run_feature_audit()

    print(
        "[5/8] Running baseline evaluation, LightGBM search, and holdout analysis.",
        flush=True,
    )
    run_training()

    print("[6/8] Fitting the selected final model and writing validation predictions.", flush=True)
    run_prediction()

    print("[7/8] Predicting the December scenario and running the provided scorer.", flush=True)
    run_december_chart()

    print("[8/8] Building the DOCX report.", flush=True)
    report_path = build_report()
    print(f"Pipeline complete. Report: {report_path}", flush=True)


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
