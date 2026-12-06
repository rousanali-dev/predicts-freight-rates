"""Time-aware LightGBM search, holdout evaluation, and model diagnostics."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import (
    evaluate_baselines,
    predict_baseline_holdout,
)
from src.config import (
    DATE_COLUMN,
    ID_COLUMN,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAIN_PATH,
    VALIDATION_PATH,
)
from src.data_quality import clean_data
from src.evaluate import regression_metrics, segmented_residual_metrics
from src.features import FreightRateFeatureEngineer
from src.split import SplitPlan, build_split_plan


MAX_ESTIMATORS = 1_200
EARLY_STOPPING_ROUNDS = 75
SEARCH_CANDIDATES = tuple(
    {
        "target_transform": target_transform,
        "num_leaves": leaves,
        "learning_rate": learning_rate,
        "min_child_samples": 20,
        "reg_lambda": 1.0,
    }
    for target_transform in ("log", "raw")
    for leaves, learning_rate in product(
        (15, 31),
        (0.03, 0.06),
    )
)

SEARCH_FOLD_PATH = OUTPUTS_DIR / "lightgbm_cv_by_fold.csv"
SEARCH_SUMMARY_PATH = OUTPUTS_DIR / "lightgbm_search.csv"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
RESIDUAL_ANALYSIS_PATH = OUTPUTS_DIR / "residual_analysis.csv"
FEATURE_IMPORTANCE_PLOT_PATH = OUTPUTS_DIR / "figures" / "feature_importance.png"
RESIDUAL_PLOT_PATH = OUTPUTS_DIR / "figures" / "residuals_by_segment.png"


@dataclass(frozen=True)
class PreparedFold:
    """Fold-specific features and original-scale evaluation targets."""

    label: str
    train_features: pd.DataFrame
    train_model_target: np.ndarray
    validation_features: pd.DataFrame
    validation_target: np.ndarray


def _align_categorical_features(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align pandas category levels to training; unseen evaluation values become missing."""
    train = train_features.copy()
    validation = validation_features.copy()
    if list(train.columns) != list(validation.columns):
        raise ValueError("Training and validation feature columns do not match")
    categorical_columns = train.select_dtypes(
        include=["object", "string", "category"]
    ).columns
    for column in categorical_columns:
        categories = sorted(train[column].dropna().astype(str).unique().tolist())
        train[column] = pd.Categorical(
            train[column].astype("string"),
            categories=categories,
        )
        validation[column] = pd.Categorical(
            validation[column].astype("string"),
            categories=categories,
        )
    return train, validation


def _prepare_partition(
    raw_train: pd.DataFrame,
    raw_validation: pd.DataFrame,
    label: str,
    target_transform: str,
) -> PreparedFold:
    """Fit cleaning and features on one partition's training data only."""
    if target_transform not in {"log", "raw"}:
        raise ValueError(f"Unsupported target transform: {target_transform}")
    expected_ids = raw_validation[ID_COLUMN].astype("string").tolist()
    cleaned_train, cleaned_validation, _ = clean_data(
        raw_train.copy(),
        raw_validation.drop(columns=[TARGET_COLUMN], errors="ignore").copy(),
    )
    if len(cleaned_train) != len(raw_train):
        raise AssertionError(f"{label} preprocessing changed training row count")
    if cleaned_validation[ID_COLUMN].astype("string").tolist() != expected_ids:
        raise AssertionError(f"{label} preprocessing changed validation IDs or order")

    train_rate = cleaned_train[TARGET_COLUMN].to_numpy(dtype=float)
    if np.any(train_rate <= 0):
        raise ValueError(f"{label} training targets must be positive")
    model_target = np.log(train_rate) if target_transform == "log" else train_rate
    engineer = FreightRateFeatureEngineer()
    train_features = engineer.fit_transform(
        cleaned_train.drop(columns=[TARGET_COLUMN]),
        model_target,
    )
    validation_features = engineer.transform(cleaned_validation)
    train_features, validation_features = _align_categorical_features(
        train_features,
        validation_features,
    )
    validation_target = raw_validation[TARGET_COLUMN].to_numpy(dtype=float)
    if np.any(validation_target <= 0) or not np.isfinite(validation_target).all():
        raise ValueError(f"{label} evaluation targets must be finite and positive")
    return PreparedFold(
        label=label,
        train_features=train_features,
        train_model_target=model_target,
        validation_features=validation_features,
        validation_target=validation_target,
    )


def _prepare_cv_folds(
    raw_train: pd.DataFrame,
    plan: SplitPlan,
) -> dict[str, tuple[PreparedFold, ...]]:
    development = raw_train.iloc[plan.development_indices]
    return {
        target_transform: tuple(
            _prepare_partition(
                development.iloc[fold.train_indices],
                development.iloc[fold.validation_indices],
                fold.label,
                target_transform,
            )
            for fold in plan.cv_folds
        )
        for target_transform in ("log", "raw")
    }


def _lightgbm_parameters(candidate: dict[str, Any], n_estimators: int) -> dict[str, Any]:
    return {
        "objective": "regression",
        "n_estimators": n_estimators,
        "max_bin": 127,
        "colsample_bytree": 0.9,
        "subsample": 0.9,
        "subsample_freq": 1,
        "reg_alpha": 0.0,
        "random_state": RANDOM_SEED,
        "bagging_seed": RANDOM_SEED,
        "feature_fraction_seed": RANDOM_SEED,
        "data_random_seed": RANDOM_SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "n_jobs": max(1, min(4, os.cpu_count() or 1)),
        **candidate,
    }


def _predict_rate(
    model: lgb.LGBMRegressor,
    features: pd.DataFrame,
    iteration: int,
    target_transform: str,
) -> np.ndarray:
    model_prediction = np.asarray(
        model.predict(features, num_iteration=iteration),
        dtype=float,
    )
    if target_transform == "log":
        predicted_rate = np.exp(model_prediction)
    elif target_transform == "raw":
        predicted_rate = model_prediction
    else:
        raise ValueError(f"Unsupported target transform: {target_transform}")
    if not np.isfinite(predicted_rate).all():
        raise ValueError("LightGBM produced non-finite predictions")
    return predicted_rate


def _run_search(
    folds_by_transform: dict[str, tuple[PreparedFold, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate eight configurations across log/raw targets and three folds."""
    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for trial_number, candidate in enumerate(SEARCH_CANDIDATES, start=1):
        trial_id = f"trial_{trial_number:02d}"
        trial_json = json.dumps(candidate, sort_keys=True)
        target_transform = str(candidate["target_transform"])
        model_candidate = {
            key: value for key, value in candidate.items() if key != "target_transform"
        }
        candidate_rows: list[dict[str, object]] = []
        for fold in folds_by_transform[target_transform]:
            model = lgb.LGBMRegressor(
                **_lightgbm_parameters(model_candidate, MAX_ESTIMATORS)
            )
            model.fit(
                fold.train_features,
                fold.train_model_target,
                eval_X=fold.validation_features,
                eval_y=(
                    np.log(fold.validation_target)
                    if target_transform == "log"
                    else fold.validation_target
                ),
                eval_metric="rmse",
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=EARLY_STOPPING_ROUNDS,
                        first_metric_only=True,
                        verbose=False,
                    ),
                    lgb.log_evaluation(period=0),
                ],
            )
            best_iteration = int(model.best_iteration_ or MAX_ESTIMATORS)
            predictions = _predict_rate(
                model,
                fold.validation_features,
                best_iteration,
                target_transform,
            )
            metric_row: dict[str, object] = {
                "trial_id": trial_id,
                "target_transform": target_transform,
                "params_json": trial_json,
                "fold": fold.label,
                "rows": int(fold.validation_target.size),
                "best_iteration": best_iteration,
                **regression_metrics(fold.validation_target, predictions),
            }
            fold_rows.append(metric_row)
            candidate_rows.append(metric_row)
            print(
                f"{trial_id} {fold.label}: best_iteration={best_iteration}, "
                f"MAE={metric_row['mae']:.3f}"
            )

        candidate_frame = pd.DataFrame(candidate_rows)
        summary_rows.append(
            {
                "trial_id": trial_id,
                "target_transform": target_transform,
                "params_json": trial_json,
                "cv_mae_mean": float(candidate_frame["mae"].mean()),
                "cv_mae_std": float(candidate_frame["mae"].std()),
                "cv_rmse_mean": float(candidate_frame["rmse"].mean()),
                "cv_rmse_std": float(candidate_frame["rmse"].std()),
                "cv_mape_pct_mean": float(candidate_frame["mape_pct"].mean()),
                "cv_mape_pct_std": float(candidate_frame["mape_pct"].std()),
                "median_best_iteration": int(
                    np.rint(candidate_frame["best_iteration"].median())
                ),
            }
        )

    return pd.DataFrame(fold_rows), pd.DataFrame(summary_rows)


def _fit_development_model(
    raw_train: pd.DataFrame,
    plan: SplitPlan,
    params: dict[str, Any],
    n_estimators: int,
    target_transform: str,
) -> tuple[lgb.LGBMRegressor, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Fit the selected configuration on pre-holdout data and prepare holdout features."""
    raw_fit = raw_train.iloc[plan.final_holdout.train_indices]
    raw_holdout = raw_train.iloc[plan.final_holdout.validation_indices]
    prepared = _prepare_partition(
        raw_fit,
        raw_holdout,
        "final holdout",
        target_transform,
    )

    model = lgb.LGBMRegressor(
        **_lightgbm_parameters(params, n_estimators)
    )
    model.fit(prepared.train_features, prepared.train_model_target)
    predictions = _predict_rate(
        model,
        prepared.validation_features,
        n_estimators,
        target_transform,
    )
    return (
        model,
        prepared.validation_features,
        raw_holdout.reset_index(drop=True),
        predictions,
    )


def _feature_importance(
    model: lgb.LGBMRegressor,
) -> pd.DataFrame:
    booster = model.booster_
    importance = pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    )
    return importance.sort_values("gain", ascending=False).reset_index(drop=True)


def _save_feature_importance(
    importance: pd.DataFrame,
    csv_path: Path,
    plot_path: Path,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(csv_path, index=False)
    top = importance.head(20).sort_values("gain", ascending=True)
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.barh(top["feature"], top["gain"], color="#176B78")
    axis.set(title="LightGBM feature importance (gain)", xlabel="Gain", ylabel="Feature")
    figure.tight_layout()
    figure.savefig(str(plot_path), dpi=160, bbox_inches="tight")
    plt.close(figure)


def _holdout_segments(
    development_frame: pd.DataFrame,
    holdout_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Build residual segments using dates, distance bands, and fit-only lane volume."""
    distance_bins = (0.0, 250.0, 500.0, 1_000.0, 1_500.0, 2_500.0, np.inf)
    distance_labels = ("0-250", "250-500", "500-1000", "1000-1500", "1500-2500", "2500+")
    distance_bucket = pd.cut(
        holdout_frame["distance"],
        bins=distance_bins,
        labels=distance_labels,
        right=False,
        include_lowest=True,
    )
    development_lane_keys = development_frame["pickup"].astype("string").str.cat(
        development_frame["delivery"].astype("string"),
        sep="|",
    )
    lane_counts = development_lane_keys.value_counts()
    holdout_lane_keys = holdout_frame["pickup"].astype("string").str.cat(
        holdout_frame["delivery"].astype("string"),
        sep="|",
    )
    volume = lane_counts.reindex(holdout_lane_keys).fillna(0).to_numpy(dtype=int)
    lane_volume = np.select(
        [volume == 0, volume <= 5, volume <= 20],
        ["unseen", "1-5", "6-20"],
        default=">20",
    )
    return pd.DataFrame(
        {
            "month": pd.to_datetime(holdout_frame[DATE_COLUMN]).dt.strftime("%Y-%m"),
            "distance_bucket": distance_bucket.astype("string"),
            "lane_volume": lane_volume,
        }
    )


def _save_residual_analysis(
    actual: np.ndarray,
    predicted: np.ndarray,
    segments: pd.DataFrame,
    csv_path: Path,
    plot_path: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    residual_metrics = segmented_residual_metrics(actual, predicted, segments)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    residual_metrics.to_csv(csv_path, index=False)

    weakest: dict[str, dict[str, object]] = {}
    figure, axes = plt.subplots(1, len(segments.columns), figsize=(15, 5))
    for axis, segment_type in zip(axes, segments.columns):
        subset = residual_metrics.loc[
            residual_metrics["segment_type"].eq(segment_type)
        ]
        if subset.empty:
            continue
        worst = subset.iloc[int(np.argmax(subset["mae"].to_numpy(dtype=float)))]
        weakest[segment_type] = {
            "segment": str(worst["segment"]),
            "rows": int(worst["rows"]),
            "mae": float(worst["mae"]),
        }
        axis.bar(subset["segment"].astype(str), subset["mae"], color="#D97925")
        axis.set_title(f"MAE by {segment_type.replace('_', ' ')}")
        axis.set_ylabel("MAE ($)")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Final holdout residual analysis")
    figure.tight_layout()
    figure.savefig(str(plot_path), dpi=160, bbox_inches="tight")
    plt.close(figure)
    return residual_metrics, weakest


def _comparison_table(
    baseline_cv: pd.DataFrame,
    baseline_holdout: dict[str, dict[str, float]],
    lightgbm_cv: dict[str, dict[str, float]],
    lightgbm_holdout: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, baseline in baseline_cv.iterrows():
        model_name = str(baseline["model"])
        row: dict[str, object] = {
            str(key): value for key, value in baseline.items()
        }
        row.update(
            {
                f"holdout_{metric}": baseline_holdout[model_name][metric]
                for metric in ("mae", "rmse", "mape_pct")
            }
        )
        rows.append(row)

    for target_transform in ("log", "raw"):
        model_name = f"lightgbm_{target_transform}_target"
        row = {
            "model": model_name,
            "cv_folds": N_CV_FOLDS,
        }
        for metric in ("mae", "rmse", "mape_pct"):
            row[f"cv_{metric}_mean"] = lightgbm_cv[target_transform][
                f"cv_{metric}_mean"
            ]
            row[f"cv_{metric}_std"] = lightgbm_cv[target_transform][
                f"cv_{metric}_std"
            ]
            row[f"holdout_{metric}"] = lightgbm_holdout[target_transform][metric]
        rows.append(row)
    return pd.DataFrame(rows)


def run_training(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
) -> dict[str, object]:
    """Run bounded time-fold tuning, final holdout evaluation, and diagnostics."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = pd.read_csv(train_path, dtype={ID_COLUMN: "string"})
    raw_validation = pd.read_csv(validation_path, dtype={ID_COLUMN: "string"})
    plan = build_split_plan(raw_train, raw_validation, n_folds=N_CV_FOLDS)

    baseline_folds, baseline_cv = evaluate_baselines(
        raw_train,
        plan,
    )
    baseline_folds.to_csv(OUTPUTS_DIR / "baseline_metrics_by_fold.csv", index=False)
    baseline_holdout_actual, baseline_holdout_predictions, holdout_fit, holdout_frame = (
        predict_baseline_holdout(raw_train, plan)
    )
    baseline_holdout = {
        model_name: regression_metrics(baseline_holdout_actual, predicted)
        for model_name, predicted in baseline_holdout_predictions.items()
    }

    prepared_folds = _prepare_cv_folds(raw_train, plan)
    cv_by_fold, search_summary = _run_search(prepared_folds)
    cv_by_fold.to_csv(SEARCH_FOLD_PATH, index=False)
    search_summary.to_csv(SEARCH_SUMMARY_PATH, index=False)

    best_by_transform: dict[str, pd.Series] = {}
    lightgbm_params: dict[str, dict[str, Any]] = {}
    lightgbm_iterations: dict[str, int] = {}
    lightgbm_cv: dict[str, dict[str, float]] = {}
    lightgbm_holdout: dict[str, dict[str, float]] = {}
    lightgbm_models: dict[str, lgb.LGBMRegressor] = {}
    lightgbm_predictions: dict[str, np.ndarray] = {}
    for target_transform in ("log", "raw"):
        best_candidate = (
            search_summary.loc[search_summary["target_transform"].eq(target_transform)]
            .sort_values(["cv_mae_mean", "cv_rmse_mean", "trial_id"])
            .iloc[0]
        )
        best_by_transform[target_transform] = best_candidate
        candidate_params = json.loads(str(best_candidate["params_json"]))
        lightgbm_params[target_transform] = {
            key: value
            for key, value in candidate_params.items()
            if key != "target_transform"
        }
        lightgbm_iterations[target_transform] = max(
            1,
            int(best_candidate["median_best_iteration"]),
        )
        lightgbm_cv[target_transform] = {
            f"cv_{metric}_{stat}": float(best_candidate[f"cv_{metric}_{stat}"])
            for metric in ("mae", "rmse", "mape_pct")
            for stat in ("mean", "std")
        }
        (
            lightgbm_models[target_transform],
            _,
            raw_holdout_frame,
            lightgbm_predictions[target_transform],
        ) = _fit_development_model(
            raw_train,
            plan,
            lightgbm_params[target_transform],
            lightgbm_iterations[target_transform],
            target_transform,
        )
        lightgbm_holdout[target_transform] = regression_metrics(
            raw_holdout_frame[TARGET_COLUMN].to_numpy(dtype=float),
            lightgbm_predictions[target_transform],
        )

    comparison = _comparison_table(
        baseline_cv,
        baseline_holdout,
        lightgbm_cv,
        lightgbm_holdout,
    )
    comparison_path = MODEL_COMPARISON_PATH
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(comparison_path, index=False)
    selected_row = comparison.iloc[
        int(np.argmin(comparison["cv_mae_mean"].to_numpy(dtype=float)))
    ]
    selected_model = str(selected_row["model"])

    selected_transform = (
        selected_model.removeprefix("lightgbm_").removesuffix("_target")
        if selected_model.startswith("lightgbm_")
        else None
    )
    if selected_transform is not None:
        chosen_actual = baseline_holdout_actual
        chosen_prediction = lightgbm_predictions[selected_transform]
    else:
        chosen_actual = baseline_holdout_actual
        chosen_prediction = baseline_holdout_predictions[selected_model]
    residual_segments = _holdout_segments(holdout_fit, holdout_frame)
    residual_metrics, weakest_segments = _save_residual_analysis(
        chosen_actual,
        chosen_prediction,
        residual_segments,
        RESIDUAL_ANALYSIS_PATH,
        RESIDUAL_PLOT_PATH,
    )

    best_lightgbm_transform = min(
        ("log", "raw"),
        key=lambda target_transform: lightgbm_cv[target_transform]["cv_mae_mean"],
    )
    best_lightgbm_model = lightgbm_models[best_lightgbm_transform]
    importance = _feature_importance(best_lightgbm_model)
    _save_feature_importance(
        importance,
        FEATURE_IMPORTANCE_PATH,
        FEATURE_IMPORTANCE_PLOT_PATH,
    )

    metrics_payload: dict[str, object] = {
        "primary_metric": "mae",
        "target_transform_selected_by_cv": selected_transform or "raw_rate_baseline",
        "selected_model_by_cv_mae": selected_model,
        "split": {
            "final_holdout_train_end": plan.final_holdout.train_end.date().isoformat(),
            "final_holdout_start": plan.final_holdout.validation_start.date().isoformat(),
            "final_holdout_end": plan.final_holdout.validation_end.date().isoformat(),
            "final_holdout_rows": int(plan.final_holdout.validation_indices.size),
            "cv_folds": len(plan.cv_folds),
        },
        "lightgbm_search": {
            "candidate_configs": len(SEARCH_CANDIDATES),
            "fold_fits": len(SEARCH_CANDIDATES) * len(prepared_folds["log"]),
            "best_by_target_transform": {
                target_transform: {
                    "trial": str(best_by_transform[target_transform]["trial_id"]),
                    "params": lightgbm_params[target_transform],
                    "median_best_iteration": lightgbm_iterations[target_transform],
                    "cv": lightgbm_cv[target_transform],
                    "final_holdout": lightgbm_holdout[target_transform],
                }
                for target_transform in ("log", "raw")
            },
            "best_lightgbm_by_cv_mae": best_lightgbm_transform,
        },
        "baselines": {
            str(row["model"]): {
                "cv": {
                    metric: {
                        "mean": float(row[f"cv_{metric}_mean"]),
                        "std": float(row[f"cv_{metric}_std"]),
                    }
                    for metric in ("mae", "rmse", "mape_pct")
                },
                "final_holdout": baseline_holdout[str(row["model"])],
            }
            for _, row in baseline_cv.iterrows()
        },
        "selected_model_holdout_metrics": {
            metric: float(selected_row[f"holdout_{metric}"])
            for metric in ("mae", "rmse", "mape_pct")
        },
        "feature_count": int(len(best_lightgbm_model.booster_.feature_name())),
        "weakest_holdout_segments": weakest_segments,
        "residual_rows": int(len(residual_metrics)),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Selected by CV MAE: {selected_model}; "
        f"best LightGBM transform: {best_lightgbm_transform}"
    )
    print(f"Holdout comparison:\n{comparison.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
    print("Highest-MAE holdout segments:")
    print(pd.DataFrame.from_dict(weakest_segments, orient="index").to_string())
    print(f"Saved metrics: {METRICS_PATH}")
    return metrics_payload


def main() -> None:
    """Run time-aware model selection using the canonical raw CSV paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    args = parser.parse_args()
    run_training(args.train, args.validation)


if __name__ == "__main__":
    main()
