"""Evaluate simple freight-rate baselines on leakage-safe time folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_COLUMNS,
    DATE_COLUMN,
    NUMERIC_FEATURE_COLUMNS,
    OUTPUTS_DIR,
    TARGET_COLUMN,
    TRAIN_PATH,
    VALIDATION_PATH,
)
from src.data_quality import clean_data
from src.evaluate import regression_metrics
from src.split import SplitPlan, build_split_plan


LANE_COLUMNS = ("pickup", "delivery")
RIDGE_ALPHA = 10.0
RIDGE_NUMERIC_COLUMNS = (*NUMERIC_FEATURE_COLUMNS, "month", "day_of_week")
FOLD_METRICS_PATH = OUTPUTS_DIR / "baseline_metrics_by_fold.csv"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"


def _lane_median_predictions(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> np.ndarray:
    """Predict lane medians, falling back to the training-fold global median."""
    global_median = float(train[TARGET_COLUMN].median())
    lane_medians = train.groupby(list(LANE_COLUMNS), observed=True)[TARGET_COLUMN].median()
    evaluation_keys = pd.MultiIndex.from_frame(evaluation.loc[:, list(LANE_COLUMNS)])
    predictions = lane_medians.reindex(evaluation_keys).to_numpy(dtype=float)
    predictions[np.isnan(predictions)] = global_median
    return predictions


def _rate_per_mile_predictions(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> np.ndarray:
    """Apply the training-fold median rate per mile to each evaluation distance."""
    rate_per_mile = train[TARGET_COLUMN] / train["distance"]
    unit_rate = float(rate_per_mile.median())
    return unit_rate * evaluation["distance"].to_numpy(dtype=float)


def _ridge_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the baseline's simple calendar features without target statistics."""
    result = frame.copy()
    result["month"] = result[DATE_COLUMN].dt.month.astype(float)
    result["day_of_week"] = result[DATE_COLUMN].dt.dayofweek.astype(float)
    return result


def _make_ridge_model() -> Pipeline:
    """Build a fold-fitted numeric and one-hot Ridge regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), list(RIDGE_NUMERIC_COLUMNS)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_COLUMNS),
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("ridge", Ridge(alpha=RIDGE_ALPHA)),
        ]
    )


def fit_ridge_model(train: pd.DataFrame) -> Pipeline:
    """Fit the selected Ridge baseline on a cleaned training frame."""
    model = _make_ridge_model()
    model.fit(
        _ridge_frame(train),
        train[TARGET_COLUMN].to_numpy(dtype=float),
    )
    return model


def predict_ridge_model(model: Pipeline, evaluation: pd.DataFrame) -> np.ndarray:
    """Predict rates for a cleaned frame using the fitted Ridge pipeline."""
    return np.asarray(model.predict(_ridge_frame(evaluation)), dtype=float)


def _clean_fold(
    raw_train: pd.DataFrame,
    raw_evaluation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit data-quality statistics on one fold's training rows only."""
    expected_ids = raw_evaluation["load_id"].astype("string").tolist()
    fold_train, fold_evaluation, _ = clean_data(
        raw_train.copy(),
        raw_evaluation.drop(columns=[TARGET_COLUMN]).copy(),
    )
    if fold_evaluation["load_id"].astype("string").tolist() != expected_ids:
        raise AssertionError("Fold preprocessing changed evaluation row order or IDs")
    return fold_train, fold_evaluation


def _fold_metrics(
    fold_name: str,
    model_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, object]:
    return {
        "fold": fold_name,
        "model": model_name,
        "rows": int(actual.size),
        **regression_metrics(actual, predicted),
    }


def _summarize_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate CV scores into mean and standard deviation by baseline."""
    metric_names = ("mae", "rmse", "mape_pct")
    grouped = fold_metrics.groupby("model")[list(metric_names)].agg(["mean", "std"])
    grouped.columns = [f"cv_{metric}_{stat}" for metric, stat in grouped.columns]
    grouped["cv_folds"] = fold_metrics.groupby("model")["fold"].nunique()
    grouped = grouped.reset_index()
    return grouped[
        [
            "model",
            "cv_folds",
            "cv_mae_mean",
            "cv_mae_std",
            "cv_rmse_mean",
            "cv_rmse_std",
            "cv_mape_pct_mean",
            "cv_mape_pct_std",
        ]
    ]


def evaluate_baselines(
    raw_train: pd.DataFrame,
    plan: SplitPlan,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all three baseline models on identical expanding-window folds."""
    development = raw_train.iloc[plan.development_indices]
    rows: list[dict[str, object]] = []

    for fold in plan.cv_folds:
        raw_fit = development.iloc[fold.train_indices]
        raw_evaluation = development.iloc[fold.validation_indices]
        fit, evaluation = _clean_fold(raw_fit, raw_evaluation)
        actual = raw_evaluation[TARGET_COLUMN].to_numpy(dtype=float)

        predictions = {
            "lane_median": _lane_median_predictions(fit, evaluation),
            "rate_per_mile": _rate_per_mile_predictions(fit, evaluation),
        }
        ridge = fit_ridge_model(fit)
        predictions["ridge_basic"] = predict_ridge_model(ridge, evaluation)

        for model_name, predicted in predictions.items():
            rows.append(_fold_metrics(fold.label, model_name, actual, predicted))

    per_fold = pd.DataFrame(rows)
    return per_fold, _summarize_metrics(per_fold)


def evaluate_baseline_holdout(
    raw_train: pd.DataFrame,
    plan: SplitPlan,
) -> dict[str, dict[str, float]]:
    """Fit the baselines on pre-holdout training rows and score the holdout once."""
    actual, predictions, _, _ = predict_baseline_holdout(raw_train, plan)
    return {
        model_name: regression_metrics(actual, predicted)
        for model_name, predicted in predictions.items()
    }


def predict_baseline_holdout(
    raw_train: pd.DataFrame,
    plan: SplitPlan,
) -> tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Return holdout labels/predictions and fold-cleaned train/evaluation frames."""
    raw_fit = raw_train.iloc[plan.final_holdout.train_indices]
    raw_evaluation = raw_train.iloc[plan.final_holdout.validation_indices]
    fit, evaluation = _clean_fold(raw_fit, raw_evaluation)
    actual = raw_evaluation[TARGET_COLUMN].to_numpy(dtype=float)

    predictions = {
        "lane_median": _lane_median_predictions(fit, evaluation),
        "rate_per_mile": _rate_per_mile_predictions(fit, evaluation),
    }
    ridge = fit_ridge_model(fit)
    predictions["ridge_basic"] = predict_ridge_model(ridge, evaluation)
    return actual, predictions, fit, evaluation


def run_baselines(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
    fold_metrics_path: Path = FOLD_METRICS_PATH,
    comparison_path: Path = MODEL_COMPARISON_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw data, evaluate CV baselines, and save fold and summary tables."""
    raw_train = pd.read_csv(train_path, dtype={"load_id": "string"})
    raw_validation = pd.read_csv(validation_path, dtype={"load_id": "string"})
    plan = build_split_plan(raw_train, raw_validation)
    fold_metrics, comparison = evaluate_baselines(raw_train, plan)

    fold_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(fold_metrics_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    print(f"Per-fold baseline metrics: {fold_metrics_path}")
    print(f"CV baseline comparison: {comparison_path}")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return fold_metrics, comparison


def main() -> None:
    """Run time-fold baseline evaluation using the canonical raw data paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--fold-metrics", type=Path, default=FOLD_METRICS_PATH)
    parser.add_argument("--comparison", type=Path, default=MODEL_COMPARISON_PATH)
    args = parser.parse_args()
    run_baselines(args.train, args.validation, args.fold_metrics, args.comparison)


if __name__ == "__main__":
    main()
