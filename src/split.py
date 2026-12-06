"""Chronological holdout and expanding-window cross-validation utilities."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DATE_COLUMN,
    N_CV_FOLDS,
    TRAIN_CLEAN_PATH,
    VALIDATION_CLEAN_PATH,
    OUTPUTS_DIR,
)


@dataclass(frozen=True)
class TimeWindow:
    """Train/validation row positions and calendar boundaries for one split."""

    label: str
    train_indices: np.ndarray
    validation_indices: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


@dataclass(frozen=True)
class SplitPlan:
    """Final holdout plus expanding-window folds on the pre-holdout data."""

    development_indices: np.ndarray
    final_holdout: TimeWindow
    cv_folds: tuple[TimeWindow, ...]
    validation_horizon_days: int


def _validated_dates(frame: pd.DataFrame, label: str, date_column: str) -> pd.Series:
    if date_column not in frame.columns:
        raise ValueError(f"{label} data is missing date column {date_column!r}")
    dates = pd.to_datetime(frame[date_column], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{label} data contains missing or invalid dates")
    return dates.dt.normalize()


def _make_window(
    label: str,
    dates: pd.Series,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
) -> TimeWindow:
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    if train_indices.size == 0 or validation_indices.size == 0:
        raise ValueError(f"{label} has an empty train or validation period")
    return TimeWindow(
        label=label,
        train_indices=train_indices,
        validation_indices=validation_indices,
        train_start=dates.iloc[train_indices].min(),
        train_end=dates.iloc[train_indices].max(),
        validation_start=dates.iloc[validation_indices].min(),
        validation_end=dates.iloc[validation_indices].max(),
    )


def build_split_plan(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    date_column: str = DATE_COLUMN,
    n_folds: int = N_CV_FOLDS,
) -> SplitPlan:
    """Build chronological splits; only dates determine row assignment.

    Final-holdout indices refer to ``train``. CV fold indices refer to
    ``train.iloc[development_indices]``.
    """
    if not 3 <= n_folds <= 5:
        raise ValueError("n_folds must be between 3 and 5")

    train_dates = _validated_dates(train, "Training", date_column)
    validation_dates = _validated_dates(validation, "Validation", date_column)
    train_end = train_dates.max()
    validation_start = validation_dates.min()
    validation_end = validation_dates.max()
    if validation_start <= train_end:
        raise ValueError("Validation dates must start after the training period")

    horizon_days = int((validation_end - validation_start).days) + 1
    holdout_start = train_end - timedelta(days=horizon_days - 1)
    development_mask = (train_dates < holdout_start).to_numpy()
    holdout_mask = (train_dates >= holdout_start).to_numpy()
    final_holdout = _make_window(
        "Final holdout",
        train_dates,
        development_mask,
        holdout_mask,
    )
    development_indices = np.flatnonzero(development_mask)
    development_dates = train_dates.iloc[development_indices].reset_index(drop=True)

    development_start = development_dates.min()
    development_end = development_dates.max()
    development_days = int((development_end - development_start).days) + 1
    initial_train_days = development_days - n_folds * horizon_days
    if initial_train_days <= 0:
        raise ValueError(
            f"Not enough pre-holdout history for {n_folds} folds of {horizon_days} days"
        )

    folds: list[TimeWindow] = []
    for fold_number in range(n_folds):
        fold_validation_start = (
            development_start
            + timedelta(days=initial_train_days + fold_number * horizon_days)
        )
        fold_validation_end = fold_validation_start + timedelta(days=horizon_days - 1)
        fold_train_mask = (development_dates < fold_validation_start).to_numpy()
        fold_validation_mask = (
            (development_dates >= fold_validation_start)
            & (development_dates <= fold_validation_end)
        ).to_numpy()
        folds.append(
            _make_window(
                f"CV fold {fold_number + 1}",
                development_dates,
                fold_train_mask,
                fold_validation_mask,
            )
        )

    return SplitPlan(
        development_indices=development_indices,
        final_holdout=final_holdout,
        cv_folds=tuple(folds),
        validation_horizon_days=horizon_days,
    )


def print_split_plan(plan: SplitPlan, train: pd.DataFrame, date_column: str = DATE_COLUMN) -> None:
    """Print ranges and row counts for the holdout and all CV folds."""
    development = train.iloc[plan.development_indices]
    windows = (plan.final_holdout, *plan.cv_folds)
    print(f"Validation horizon: {plan.validation_horizon_days} calendar days")
    print(
        f"Development period: {development[date_column].min().date()} to "
        f"{development[date_column].max().date()} ({len(development):,} rows)"
    )
    for window in windows:
        print(
            f"{window.label}: train {window.train_start.date()} to {window.train_end.date()} "
            f"({len(window.train_indices):,} rows); validation "
            f"{window.validation_start.date()} to {window.validation_end.date()} "
            f"({len(window.validation_indices):,} rows)"
        )


def save_timeline(plan: SplitPlan, output_path: Path) -> None:
    """Save a readable timeline of development, CV, and final holdout windows."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    windows = [*plan.cv_folds, plan.final_holdout]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for row, window in enumerate(windows):
        train_start = mdates.date2num(window.train_start.to_pydatetime())
        train_end = mdates.date2num(window.train_end.to_pydatetime())
        validation_start = mdates.date2num(window.validation_start.to_pydatetime())
        validation_end = mdates.date2num(window.validation_end.to_pydatetime())
        axis.barh(
            row,
            train_end - train_start + 1,
            left=train_start,
            height=0.56,
            color="#176B78",
            label="Training window" if row == 0 else None,
        )
        axis.barh(
            row,
            validation_end - validation_start + 1,
            left=validation_start,
            height=0.56,
            color="#D97925",
            label="Validation window" if row == 0 else None,
        )

    axis.set_yticks(range(len(windows)), [window.label for window in windows])
    axis.invert_yaxis()
    axis.set_title("Expanding-window CV and final chronological holdout")
    axis.set_xlabel("Date")
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(str(output_path), dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_split(
    train_path: Path = TRAIN_CLEAN_PATH,
    validation_path: Path = VALIDATION_CLEAN_PATH,
    output_path: Path = OUTPUTS_DIR / "figures" / "cv_folds_timeline.png",
    n_folds: int = N_CV_FOLDS,
) -> SplitPlan:
    """Load cleaned files, build the split plan, print it, and save its timeline."""
    train = pd.read_csv(train_path, parse_dates=[DATE_COLUMN])
    validation = pd.read_csv(validation_path, parse_dates=[DATE_COLUMN])
    plan = build_split_plan(train, validation, n_folds=n_folds)
    print_split_plan(plan, train)
    save_timeline(plan, output_path)
    print(f"Created split timeline: {output_path}")
    return plan


def main() -> None:
    """Run split planning with default cleaned input paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_CLEAN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_CLEAN_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_DIR / "figures" / "cv_folds_timeline.png",
    )
    parser.add_argument("--n-folds", type=int, choices=range(3, 6), default=N_CV_FOLDS)
    args = parser.parse_args()
    run_split(args.train, args.validation, args.output, args.n_folds)


if __name__ == "__main__":
    main()
