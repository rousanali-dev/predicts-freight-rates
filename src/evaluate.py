"""Regression metrics shared by baseline and final-model evaluation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
) -> dict[str, float]:
    """Return MAE, RMSE, and percentage MAPE after validating inputs."""
    actual = np.asarray(list(y_true), dtype=float).reshape(-1)
    predicted = np.asarray(list(y_pred), dtype=float).reshape(-1)
    if actual.size == 0:
        raise ValueError("Cannot evaluate an empty target array")
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have matching shapes")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must all be finite")
    if np.equal(actual, 0).any():
        raise ValueError("MAPE is undefined for zero-valued actual targets")

    residuals = predicted - actual
    return {
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(np.square(residuals)))),
        "mape_pct": float(np.mean(np.abs(residuals / actual)) * 100.0),
    }


def segmented_residual_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    segments: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize errors by each supplied categorical segment column."""
    actual = np.asarray(list(y_true), dtype=float).reshape(-1)
    predicted = np.asarray(list(y_pred), dtype=float).reshape(-1)
    if len(segments) != actual.size or actual.shape != predicted.shape:
        raise ValueError("Targets, predictions, and segment rows must have matching lengths")

    rows: list[dict[str, object]] = []
    residuals = predicted - actual
    for column in segments.columns:
        labels = segments[column].astype("string").fillna("unknown").to_numpy()
        for label in pd.unique(labels):
            mask = labels == label
            metrics = regression_metrics(actual[mask], predicted[mask])
            rows.append(
                {
                    "segment_type": column,
                    "segment": str(label),
                    "rows": int(mask.sum()),
                    "mean_error": float(np.mean(residuals[mask])),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)
