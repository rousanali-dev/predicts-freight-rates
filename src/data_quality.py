"""Validate, clean, and log issues in the supplied freight-rate CSV files."""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    CITY_ALIASES,
    CITY_COLUMNS,
    DATA_QUALITY_LOG_PATH,
    DATE_COLUMN,
    ID_COLUMN,
    NUMERIC_FEATURE_COLUMNS,
    OUTLIER_CLIP_COLUMNS,
    TARGET_COLUMN,
    TRAIN_CLEAN_PATH,
    TRAIN_PATH,
    VALIDATION_CLEAN_PATH,
    VALIDATION_PATH,
)


TRAIN_REQUIRED_COLUMNS = {
    ID_COLUMN,
    DATE_COLUMN,
    TARGET_COLUMN,
    *CATEGORICAL_COLUMNS,
    *NUMERIC_FEATURE_COLUMNS,
}
VALIDATION_REQUIRED_COLUMNS = TRAIN_REQUIRED_COLUMNS - {TARGET_COLUMN}
LOG_COLUMNS = ("issue", "how_detected", "count", "fix")


@dataclass(frozen=True)
class IssueRecord:
    """One auditable data-quality check or correction."""

    issue: str
    how_detected: str
    count: int
    fix: str


def _record(
    issues: list[IssueRecord],
    dataset: str,
    issue: str,
    how_detected: str,
    count: int,
    fix: str,
) -> None:
    issues.append(
        IssueRecord(
            issue=f"{dataset}:{issue}",
            how_detected=how_detected,
            count=int(count),
            fix=fix,
        )
    )


def _read_frame(path: Path, label: str, required_columns: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} input file does not exist: {path}")
    frame = pd.read_csv(path, dtype={ID_COLUMN: "string"})
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{label} input is missing required columns: {missing_columns}")
    return frame


def _validate_ids(frame: pd.DataFrame, label: str) -> None:
    ids = frame[ID_COLUMN].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{label} input contains missing or blank {ID_COLUMN} values")


def _deduplicate_training(frame: pd.DataFrame, issues: list[IssueRecord]) -> pd.DataFrame:
    full_duplicates = int(frame.duplicated().sum())
    _record(
        issues,
        "training",
        "full_row_duplicates",
        "Exact duplicate rows detected with DataFrame.duplicated().",
        full_duplicates,
        "Removed later exact duplicates; retained the first row.",
    )
    cleaned = frame.drop_duplicates(keep="first").copy()

    duplicate_ids = int(cleaned[ID_COLUMN].duplicated().sum())
    _record(
        issues,
        "training",
        "load_id_duplicates",
        f"Repeated {ID_COLUMN} values counted after exact-row deduplication.",
        duplicate_ids,
        "Conflicting rows for one ID cannot be safely resolved; pipeline stops if any remain.",
    )
    if duplicate_ids:
        raise ValueError("Training input has conflicting rows with duplicate load_id values")
    return cleaned


def _normalize_categories(
    frame: pd.DataFrame,
    dataset: str,
    issues: list[IssueRecord],
) -> pd.DataFrame:
    normalized = frame.copy()
    alias_map = {key.strip().casefold(): value.strip().casefold() for key, value in CITY_ALIASES.items()}
    for column in CATEGORICAL_COLUMNS:
        original = normalized[column].astype("string")
        values = original.str.strip().str.casefold()
        if column in CITY_COLUMNS and alias_map:
            values = values.replace(alias_map)
        changed = int(original.fillna("").ne(values.fillna("")).sum())
        normalized[column] = values
        _record(
            issues,
            dataset,
            f"category_normalization:{column}",
            "Compared categories before and after trimming whitespace, case-folding, and verified aliases.",
            changed,
            "Applied deterministic normalization; no aliases are configured unless verified.",
        )
    return normalized


def _parse_dates(
    frame: pd.DataFrame,
    dataset: str,
    issues: list[IssueRecord],
) -> pd.DataFrame:
    parsed = frame.copy()
    raw_dates = parsed[DATE_COLUMN]
    dates = pd.to_datetime(raw_dates, errors="coerce")
    invalid = int((raw_dates.notna() & dates.isna()).sum())
    missing = int(raw_dates.isna().sum())
    _record(
        issues,
        dataset,
        "invalid_dates",
        "Parsed date values with pandas.to_datetime(errors='coerce').",
        invalid,
        "Invalid dates cannot be imputed safely for time-aware validation; pipeline stops if any exist.",
    )
    _record(
        issues,
        dataset,
        "missing_dates",
        "Counted null values in the parsed date column.",
        missing,
        "Missing dates cannot be imputed safely for time-aware validation; pipeline stops if any exist.",
    )
    if invalid or missing:
        raise ValueError(f"{dataset} input has missing or invalid dates")
    parsed[DATE_COLUMN] = dates
    return parsed


def _prepare_numeric_features(
    frame: pd.DataFrame,
    dataset: str,
    issues: list[IssueRecord],
) -> pd.DataFrame:
    prepared = frame.copy()
    for column in NUMERIC_FEATURE_COLUMNS:
        original = prepared[column]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid_numeric = int((original.notna() & numeric.isna()).sum())
        non_finite = int((numeric.notna() & ~np.isfinite(numeric)).sum())
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        _record(
            issues,
            dataset,
            f"invalid_numeric:{column}",
            "Counted non-null values that failed numeric conversion.",
            invalid_numeric,
            "Converted invalid feature values to missing for train-fitted imputation.",
        )
        _record(
            issues,
            dataset,
            f"non_finite_numeric:{column}",
            "Counted positive and negative infinity after numeric conversion.",
            non_finite,
            "Converted non-finite feature values to missing for train-fitted imputation.",
        )
        prepared[column] = numeric

    for column in ("pickup_lat", "delivery_lat"):
        invalid = prepared[column].notna() & ~prepared[column].between(-90, 90)
        count = int(invalid.sum())
        prepared.loc[invalid, column] = np.nan
        _record(
            issues,
            dataset,
            f"invalid_coordinate:{column}",
            "Latitude must be within [-90, 90].",
            count,
            "Set impossible coordinates to missing; they are imputed from the training median.",
        )
    for column in ("pickup_lon", "delivery_lon"):
        invalid = prepared[column].notna() & ~prepared[column].between(-180, 180)
        count = int(invalid.sum())
        prepared.loc[invalid, column] = np.nan
        _record(
            issues,
            dataset,
            f"invalid_coordinate:{column}",
            "Longitude must be within [-180, 180].",
            count,
            "Set impossible coordinates to missing; they are imputed from the training median.",
        )

    for column, condition, rule in (
        ("distance", prepared["distance"].le(0), "Distance must be greater than zero."),
        ("weight", prepared["weight"].le(0), "Weight must be greater than zero."),
    ):
        count = int(condition.sum())
        prepared.loc[condition, column] = np.nan
        _record(
            issues,
            dataset,
            f"impossible_value:{column}",
            rule,
            count,
            "Set impossible values to missing; impute using the training median.",
        )

    return prepared


def _prepare_target(frame: pd.DataFrame, issues: list[IssueRecord]) -> pd.DataFrame:
    prepared = frame.copy()
    original = prepared[TARGET_COLUMN]
    target = pd.to_numeric(original, errors="coerce")
    invalid = int((original.notna() & target.isna()).sum())
    missing = int(original.isna().sum())
    invalid_domain = int((target.notna() & (~np.isfinite(target) | target.le(0))).sum())
    _record(
        issues,
        "training",
        "invalid_target",
        "Checked posted_rate for failed conversion, missing/non-finite values, and non-positive rates.",
        invalid + missing + invalid_domain,
        "Target labels are not imputed or clipped; pipeline stops if a label is invalid.",
    )
    if invalid or missing or invalid_domain:
        raise ValueError("Training input contains missing, non-finite, or non-positive posted_rate labels")

    q1 = float(target.quantile(0.25))
    q3 = float(target.quantile(0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int((target.lt(lower) | target.gt(upper)).sum())
    _record(
        issues,
        "training",
        "target_iqr_outliers",
        f"Flagged posted_rate outside training-only 1.5×IQR fences [{lower:.6g}, {upper:.6g}].",
        outliers,
        "Retained valid target labels; high freight rates are not assumed corrupt without domain evidence.",
    )
    prepared[TARGET_COLUMN] = target.astype(float)
    return prepared


def _fit_fill_values(train: pd.DataFrame) -> tuple[dict[str, float], dict[str, str]]:
    numeric_medians: dict[str, float] = {}
    for column in NUMERIC_FEATURE_COLUMNS:
        values = train[column].dropna()
        if values.empty:
            raise ValueError(f"Cannot fit an imputation value: training feature {column!r} is all missing")
        numeric_medians[column] = float(values.median())

    category_modes: dict[str, str] = {}
    for column in CATEGORICAL_COLUMNS:
        values = train[column].dropna()
        if values.empty:
            raise ValueError(f"Cannot fit an imputation value: training category {column!r} is all missing")
        category_modes[column] = str(values.mode().iloc[0])
    return numeric_medians, category_modes


def _impute_missing(
    frame: pd.DataFrame,
    dataset: str,
    numeric_medians: dict[str, float],
    category_modes: dict[str, str],
    issues: list[IssueRecord],
) -> pd.DataFrame:
    imputed = frame.copy()
    for column in NUMERIC_FEATURE_COLUMNS:
        count = int(imputed[column].isna().sum())
        _record(
            issues,
            dataset,
            f"missing_or_invalid:{column}",
            "Counted missing values after numeric parsing and physical-range checks.",
            count,
            f"Filled with training median {numeric_medians[column]:.8g}; validation uses training-fitted value.",
        )
        imputed[column] = imputed[column].fillna(numeric_medians[column])
    for column in CATEGORICAL_COLUMNS:
        count = int(imputed[column].isna().sum())
        _record(
            issues,
            dataset,
            f"missing_category:{column}",
            "Counted missing values after category normalization.",
            count,
            f"Filled with training mode {category_modes[column]!r}.",
        )
        imputed[column] = imputed[column].fillna(category_modes[column])
    return imputed


def _fit_outlier_bounds(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for column in OUTLIER_CLIP_COLUMNS:
        values = train[column].dropna()
        q1, q3 = (float(value) for value in values.quantile([0.25, 0.75]))
        iqr = q3 - q1
        bounds[column] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def _clip_outliers(
    frame: pd.DataFrame,
    dataset: str,
    bounds: dict[str, tuple[float, float]],
    issues: list[IssueRecord],
) -> pd.DataFrame:
    clipped = frame.copy()
    for column, (lower, upper) in bounds.items():
        mask = clipped[column].lt(lower) | clipped[column].gt(upper)
        count = int(mask.sum())
        _record(
            issues,
            dataset,
            f"iqr_outliers:{column}",
            f"Applied training-only 1.5×IQR fences [{lower:.6g}, {upper:.6g}].",
            count,
            "Clipped feature values to the training-derived fences.",
        )
        clipped[column] = clipped[column].clip(lower=lower, upper=upper)
    return clipped


def clean_data(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean both datasets using fit statistics derived exclusively from training."""
    issues: list[IssueRecord] = []
    _validate_ids(train, "Training")
    _validate_ids(validation, "Validation")

    validation_duplicate_ids = int(validation[ID_COLUMN].duplicated().sum())
    _record(
        issues,
        "validation",
        "load_id_duplicates",
        f"Counted repeated {ID_COLUMN} values.",
        validation_duplicate_ids,
        "Validation rows are never removed; pipeline stops if IDs are duplicated.",
    )
    validation_full_duplicates = int(validation.duplicated().sum())
    _record(
        issues,
        "validation",
        "full_row_duplicates",
        "Exact duplicate rows detected with DataFrame.duplicated().",
        validation_full_duplicates,
        "Validation rows are never removed.",
    )
    if validation_duplicate_ids:
        raise ValueError("Validation input contains duplicate load_id values; no rows were removed")

    train = _deduplicate_training(train, issues)
    train = _normalize_categories(train, "training", issues)
    validation = _normalize_categories(validation, "validation", issues)
    train = _parse_dates(train, "training", issues)
    validation = _parse_dates(validation, "validation", issues)
    train = _prepare_numeric_features(train, "training", issues)
    validation = _prepare_numeric_features(validation, "validation", issues)
    train = _prepare_target(train, issues)

    numeric_medians, category_modes = _fit_fill_values(train)
    bounds = _fit_outlier_bounds(train)
    train = _impute_missing(train, "training", numeric_medians, category_modes, issues)
    validation = _impute_missing(validation, "validation", numeric_medians, category_modes, issues)
    train = _clip_outliers(train, "training", bounds, issues)
    validation = _clip_outliers(validation, "validation", bounds, issues)

    train_categories = {
        column: set(train[column].dropna().astype(str))
        for column in CATEGORICAL_COLUMNS
    }
    for column in CATEGORICAL_COLUMNS:
        unseen = set(validation[column].dropna().astype(str)) - train_categories[column]
        _record(
            issues,
            "validation",
            f"unseen_categories:{column}",
            "Compared normalized validation values with normalized training categories.",
            len(unseen),
            f"Preserved unseen values for model-time unknown-category handling: {sorted(unseen)}",
        )

    issue_log = pd.DataFrame((asdict(issue) for issue in issues), columns=LOG_COLUMNS)
    if len(validation) != len(validation.drop_duplicates(subset=[ID_COLUMN])):
        raise AssertionError("Validation row preservation check failed")
    if train[TARGET_COLUMN].isna().any() or not np.isfinite(train[TARGET_COLUMN]).all():
        raise AssertionError("Cleaned target contains missing or non-finite values")
    return train, validation, issue_log


def _write_csv_atomically(frame: pd.DataFrame, output_path: Path) -> None:
    """Write a CSV via a same-directory temporary file to avoid partial outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        frame.to_csv(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_data_quality(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
    train_output: Path = TRAIN_CLEAN_PATH,
    validation_output: Path = VALIDATION_CLEAN_PATH,
    issue_log_path: Path = DATA_QUALITY_LOG_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw inputs, clean them, and write processed data plus the issue log."""
    train = _read_frame(train_path, "Training", TRAIN_REQUIRED_COLUMNS)
    validation = _read_frame(validation_path, "Validation", VALIDATION_REQUIRED_COLUMNS)
    cleaned_train, cleaned_validation, issue_log = clean_data(train, validation)
    _write_csv_atomically(cleaned_train, train_output)
    _write_csv_atomically(cleaned_validation, validation_output)
    _write_csv_atomically(issue_log, issue_log_path)
    return cleaned_train, cleaned_validation, issue_log


def main() -> None:
    """Run data-quality processing using default project paths or CLI overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--train-output", type=Path, default=TRAIN_CLEAN_PATH)
    parser.add_argument("--validation-output", type=Path, default=VALIDATION_CLEAN_PATH)
    parser.add_argument("--issue-log", type=Path, default=DATA_QUALITY_LOG_PATH)
    args = parser.parse_args()

    train, validation, issues = run_data_quality(
        args.train,
        args.validation,
        args.train_output,
        args.validation_output,
        args.issue_log,
    )
    print(f"Cleaned training rows: {len(train)} -> {args.train_output}")
    print(f"Preserved validation rows: {len(validation)} -> {args.validation_output}")
    print(f"Issue log records: {len(issues)} -> {args.issue_log}")


if __name__ == "__main__":
    main()
