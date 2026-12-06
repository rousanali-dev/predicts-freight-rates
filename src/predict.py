"""Fit the CV-selected Ridge model and create the validation submission."""

from __future__ import annotations

import argparse
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import (
    RIDGE_NUMERIC_COLUMNS,
    fit_ridge_model,
    predict_ridge_model,
)
from src.config import (
    CATEGORICAL_COLUMNS,
    FEATURE_PIPELINE_PATH,
    FINAL_MODEL_PATH,
    ID_COLUMN,
    SUBMISSION_COPY_PATH,
    SUBMISSION_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    VALIDATION_TEMPLATE_PATH,
)
from src.data_quality import _write_csv_atomically, clean_data


def _read_inputs(
    train_path: Path,
    validation_path: Path,
    template_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_path, dtype={ID_COLUMN: "string"})
    validation = pd.read_csv(validation_path, dtype={ID_COLUMN: "string"})
    template = pd.read_csv(template_path, dtype={ID_COLUMN: "string"})
    if list(template.columns) != [ID_COLUMN, "predicted_rate"]:
        raise ValueError(
            "Prediction template must contain exactly load_id,predicted_rate"
        )
    if validation[ID_COLUMN].isna().any() or validation[ID_COLUMN].duplicated().any():
        raise ValueError("Validation input must have unique, non-missing load IDs")
    if template[ID_COLUMN].isna().any() or template[ID_COLUMN].duplicated().any():
        raise ValueError("Prediction template must have unique, non-missing load IDs")
    if set(validation[ID_COLUMN]) != set(template[ID_COLUMN]):
        raise ValueError("Template load IDs do not match validation load IDs")
    return train, validation, template


def _write_pickle_atomically(value: object, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_prediction(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
    template_path: Path = VALIDATION_TEMPLATE_PATH,
    submission_path: Path = SUBMISSION_PATH,
    submission_copy_path: Path = SUBMISSION_COPY_PATH,
    model_path: Path = FINAL_MODEL_PATH,
    feature_pipeline_path: Path = FEATURE_PIPELINE_PATH,
) -> pd.DataFrame:
    """Fit on all labeled training rows and write predictions in template order."""
    raw_train, raw_validation, template = _read_inputs(
        train_path,
        validation_path,
        template_path,
    )
    train, validation, _ = clean_data(raw_train, raw_validation)
    model = fit_ridge_model(train)
    validation_predictions = predict_ridge_model(model, validation)
    if validation_predictions.size != len(validation):
        raise AssertionError("Prediction count does not match validation row count")
    if not np.isfinite(validation_predictions).all():
        raise ValueError("Model produced non-finite validation predictions")
    if np.any(validation_predictions <= 0):
        raise ValueError("Model produced non-positive freight-rate predictions")

    prediction_by_id = pd.Series(
        validation_predictions,
        index=validation[ID_COLUMN].astype("string"),
    )
    submission = template.copy()
    submission["predicted_rate"] = submission[ID_COLUMN].map(prediction_by_id)
    if submission["predicted_rate"].isna().any():
        raise AssertionError("Some template load IDs have no prediction")
    submission["predicted_rate"] = submission["predicted_rate"].astype(float)

    _write_csv_atomically(submission, submission_path)
    _write_csv_atomically(submission, submission_copy_path)
    _write_pickle_atomically(model, model_path)
    feature_pipeline = {
        "preprocessor": model.named_steps["preprocessor"],
        "numeric_columns": RIDGE_NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "calendar_features": ("month", "day_of_week"),
    }
    _write_pickle_atomically(feature_pipeline, feature_pipeline_path)
    print(f"Saved {len(submission)} predictions to {submission_path}")
    print(f"Saved final Ridge model to {model_path}")
    print(f"Saved fitted feature pipeline to {feature_pipeline_path}")
    return submission


def main() -> None:
    """Run final model fitting and validation prediction with optional paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--template", type=Path, default=VALIDATION_TEMPLATE_PATH)
    parser.add_argument("--output", type=Path, default=SUBMISSION_PATH)
    parser.add_argument("--outputs-copy", type=Path, default=SUBMISSION_COPY_PATH)
    parser.add_argument("--model", type=Path, default=FINAL_MODEL_PATH)
    parser.add_argument("--feature-pipeline", type=Path, default=FEATURE_PIPELINE_PATH)
    args = parser.parse_args()
    run_prediction(
        args.train,
        args.validation,
        args.template,
        args.output,
        args.outputs_copy,
        args.model,
        args.feature_pipeline,
    )


if __name__ == "__main__":
    main()
