"""Predict the fixed December scenario and run the provided scorer."""

from __future__ import annotations

import argparse
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.baselines import predict_ridge_model
from src.config import (
    CITY_ALIASES,
    DECEMBER_CHART_PATH,
    DECEMBER_INPUT_PATH,
    DECEMBER_PREDICTIONS_PATH,
    DATE_COLUMN,
    FINAL_MODEL_PATH,
    ID_COLUMN,
    ROOT_DIR,
    SCORER_RESULTS_DIR,
    SUBMISSION_PATH,
    TRAIN_PATH,
)
from src.data_quality import _write_csv_atomically, clean_data


DECEMBER_COLUMNS = (
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    DATE_COLUMN,
    "predicted_rate",
)


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def _normalize_city(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.casefold()
    aliases = {
        key.strip().casefold(): value.strip().casefold()
        for key, value in CITY_ALIASES.items()
    }
    return normalized.replace(aliases)


def _city_coordinate_lookup(
    training: pd.DataFrame,
    city_column: str,
    latitude_column: str,
    longitude_column: str,
) -> pd.DataFrame:
    city_coordinates = training.loc[
        :, [city_column, latitude_column, longitude_column]
    ].copy()
    city_coordinates[city_column] = _normalize_city(city_coordinates[city_column])
    for column in (latitude_column, longitude_column):
        city_coordinates[column] = pd.to_numeric(
            city_coordinates[column],
            errors="coerce",
        )
    city_coordinates = city_coordinates.dropna(
        subset=[city_column, latitude_column, longitude_column]
    )
    city_coordinates = city_coordinates.loc[
        city_coordinates[latitude_column].between(-90, 90)
        & city_coordinates[longitude_column].between(-180, 180)
    ]
    if city_coordinates.empty:
        raise ValueError(f"No valid training coordinates found for {city_column}")
    return city_coordinates.groupby(city_column, observed=True)[
        [latitude_column, longitude_column]
    ].median()


def _prepare_december_features(
    training: pd.DataFrame,
    december: pd.DataFrame,
) -> pd.DataFrame:
    if tuple(december.columns) != DECEMBER_COLUMNS:
        raise ValueError(
            "December input must contain the original seven columns in order"
        )

    features = december.drop(columns=["predicted_rate"]).copy()
    features.insert(
        0,
        ID_COLUMN,
        [f"DEC-{index:06d}" for index in range(1, len(features) + 1)],
    )
    for city_column, latitude_column, longitude_column in (
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ):
        lookup = _city_coordinate_lookup(
            training,
            city_column,
            latitude_column,
            longitude_column,
        )
        city_keys = _normalize_city(features[city_column])
        features[latitude_column] = city_keys.map(lookup[latitude_column])
        features[longitude_column] = city_keys.map(lookup[longitude_column])
        if features[[latitude_column, longitude_column]].isna().any().any():
            unknown = sorted(
                city_keys.loc[
                    features[latitude_column].isna()
                    | features[longitude_column].isna()
                ].dropna().unique()
            )
            raise ValueError(
                f"No training coordinates found for {city_column}: {unknown}"
            )

    features["market_index"] = np.nan
    features["quote_signal"] = np.nan
    return features


def _load_model(model_path: Path) -> Pipeline:
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a fitted sklearn Pipeline at {model_path}")
    if not {"preprocessor", "ridge"}.issubset(model.named_steps):
        raise ValueError(f"Model at {model_path} is not the selected Ridge pipeline")
    return model


def run_december_chart(
    december_input_path: Path = DECEMBER_INPUT_PATH,
    december_predictions_path: Path = DECEMBER_PREDICTIONS_PATH,
    validation_predictions_path: Path = SUBMISSION_PATH,
    model_path: Path = FINAL_MODEL_PATH,
    scorer_results_dir: Path = SCORER_RESULTS_DIR,
    chart_path: Path = DECEMBER_CHART_PATH,
) -> pd.DataFrame:
    """Create December predictions and validate them with the supplied scorer."""
    december_input_path = _rooted(december_input_path)
    december_predictions_path = _rooted(december_predictions_path)
    validation_predictions_path = _rooted(validation_predictions_path)
    model_path = _rooted(model_path)
    scorer_results_dir = _rooted(scorer_results_dir)
    chart_path = _rooted(chart_path)

    if not validation_predictions_path.is_file():
        raise FileNotFoundError(
            f"Validation submission is required before scoring: "
            f"{validation_predictions_path}"
        )
    raw_training = pd.read_csv(TRAIN_PATH, dtype={ID_COLUMN: "string"})
    december = pd.read_csv(december_input_path)
    december_features = _prepare_december_features(raw_training, december)
    _, cleaned_december, _ = clean_data(
        raw_training,
        december_features,
    )
    model = _load_model(model_path)
    predictions = predict_ridge_model(model, cleaned_december)
    if predictions.size != len(december):
        raise AssertionError("December prediction count does not match input rows")
    if not np.isfinite(predictions).all():
        raise ValueError("Model produced non-finite December predictions")
    if np.any(predictions <= 0):
        raise ValueError("Model produced non-positive December predictions")

    completed_december = december.copy()
    completed_december["predicted_rate"] = predictions
    _write_csv_atomically(completed_december, december_predictions_path)

    score_script = ROOT_DIR / "score.py"
    subprocess.run(
        [
            sys.executable,
            str(score_script),
            "--predictions",
            str(validation_predictions_path),
            "--december-predictions",
            str(december_predictions_path),
            "--output-dir",
            str(scorer_results_dir),
        ],
        cwd=ROOT_DIR,
        check=True,
    )
    scorer_chart = scorer_results_dir / "candidate_december.png"
    if not scorer_chart.is_file():
        raise FileNotFoundError(f"Scorer did not create its chart: {scorer_chart}")
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scorer_chart, chart_path)
    print(f"Saved completed December predictions to {december_predictions_path}")
    print(f"Saved chart to {chart_path}")
    return completed_december


def main() -> None:
    """Run December prediction and scorer flow with optional path overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--december-input", type=Path, default=DECEMBER_INPUT_PATH)
    parser.add_argument(
        "--december-output",
        type=Path,
        default=DECEMBER_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--validation-predictions",
        type=Path,
        default=SUBMISSION_PATH,
    )
    parser.add_argument("--model", type=Path, default=FINAL_MODEL_PATH)
    parser.add_argument("--scorer-output-dir", type=Path, default=SCORER_RESULTS_DIR)
    parser.add_argument("--chart-output", type=Path, default=DECEMBER_CHART_PATH)
    args = parser.parse_args()
    run_december_chart(
        args.december_input,
        args.december_output,
        args.validation_predictions,
        args.model,
        args.scorer_output_dir,
        args.chart_output,
    )


if __name__ == "__main__":
    main()
