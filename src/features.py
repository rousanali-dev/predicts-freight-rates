"""Fold-fitted freight-rate feature engineering with leakage-safe target means."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    DATE_COLUMN,
    ID_COLUMN,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_AGGREGATE_SMOOTHING,
    TARGET_COLUMN,
    TRAIN_PATH,
    VALIDATION_PATH,
)
from src.data_quality import clean_data
from src.split import build_split_plan


AGGREGATE_KEYS = ("lane_key", "pickup", "delivery", "equipment")
TARGET_AGGREGATE_FEATURES = {
    key: f"{key}_target_mean" for key in AGGREGATE_KEYS
}
DISTANCE_BINS = (0.0, 250.0, 500.0, 1_000.0, 1_500.0, 2_500.0, np.inf)
DISTANCE_LABELS = ("0_250", "250_500", "500_1000", "1000_1500", "1500_2500", "2500_plus")
EARTH_RADIUS_MILES = 3_958.8


def _target_array(target: object, expected_rows: int) -> np.ndarray:
    values = np.asarray(target, dtype=float).reshape(-1)
    if values.size != expected_rows:
        raise ValueError("Target length must match the feature row count")
    if values.size < 2:
        raise ValueError("At least two training rows are required for target aggregates")
    if not np.isfinite(values).all():
        raise ValueError("Target values used for aggregates must be finite")
    return values


def _base_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create target-independent temporal, distance, location, and interaction features."""
    required = {DATE_COLUMN, *CATEGORICAL_COLUMNS, *NUMERIC_FEATURE_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")

    feature_columns = [DATE_COLUMN, *CATEGORICAL_COLUMNS, *NUMERIC_FEATURE_COLUMNS]
    features = frame.loc[:, feature_columns].copy()
    dates = pd.to_datetime(features.pop(DATE_COLUMN), errors="coerce")
    if dates.isna().any():
        raise ValueError("Feature input contains missing or invalid dates")

    features["month"] = dates.dt.month.astype("int8")
    features["day_of_week"] = dates.dt.dayofweek.astype("int8")
    features["iso_week"] = dates.dt.isocalendar().week.astype("int16")
    features["is_month_end"] = dates.dt.is_month_end.astype("int8")
    month_angle = 2.0 * np.pi * (dates.dt.month.to_numpy(dtype=float) - 1.0) / 12.0
    weekday_angle = 2.0 * np.pi * dates.dt.dayofweek.to_numpy(dtype=float) / 7.0
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)
    features["day_of_week_sin"] = np.sin(weekday_angle)
    features["day_of_week_cos"] = np.cos(weekday_angle)

    distance = pd.to_numeric(features["distance"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError("Distance features must be finite and positive after data cleaning")
    features["log_distance"] = np.log1p(distance)
    features["sqrt_distance"] = np.sqrt(distance)
    features["distance_squared"] = np.square(distance)

    pickup_lat = pd.to_numeric(features["pickup_lat"], errors="coerce").to_numpy(dtype=float)
    pickup_lon = pd.to_numeric(features["pickup_lon"], errors="coerce").to_numpy(dtype=float)
    delivery_lat = pd.to_numeric(features["delivery_lat"], errors="coerce").to_numpy(dtype=float)
    delivery_lon = pd.to_numeric(features["delivery_lon"], errors="coerce").to_numpy(dtype=float)
    coordinates = np.column_stack((pickup_lat, pickup_lon, delivery_lat, delivery_lon))
    if not np.isfinite(coordinates).all():
        raise ValueError("Coordinate features must be finite after data cleaning")

    lat1, lat2 = np.radians(pickup_lat), np.radians(delivery_lat)
    delta_lat = lat2 - lat1
    delta_lon = np.radians(delivery_lon - pickup_lon)
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2.0) ** 2
    )
    geodesic_distance = (
        2.0
        * EARTH_RADIUS_MILES
        * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    )
    features["geodesic_distance_miles"] = geodesic_distance
    features["road_to_geodesic_ratio"] = distance / np.maximum(geodesic_distance, 1.0)

    pickup = features["pickup"].astype("string").fillna("__missing__")
    delivery = features["delivery"].astype("string").fillna("__missing__")
    equipment = features["equipment"].astype("string").fillna("__missing__")
    features["lane_key"] = pickup + "|" + delivery

    distance_band = pd.Series(
        pd.cut(
            distance,
            bins=DISTANCE_BINS,
            labels=DISTANCE_LABELS,
            right=False,
            include_lowest=True,
        ).astype("string"),
        index=features.index,
        dtype="string",
    )
    features["equipment_distance_band"] = equipment.str.cat(distance_band, sep="|")

    pickup_lat_cell = np.floor(pickup_lat / 5.0).astype(np.int16).astype(str)
    pickup_lon_cell = np.floor(pickup_lon / 5.0).astype(np.int16).astype(str)
    delivery_lat_cell = np.floor(delivery_lat / 5.0).astype(np.int16).astype(str)
    delivery_lon_cell = np.floor(delivery_lon / 5.0).astype(np.int16).astype(str)
    features["origin_geo_cell"] = pickup_lat_cell + ":" + pickup_lon_cell
    features["destination_geo_cell"] = delivery_lat_cell + ":" + delivery_lon_cell
    return features.reset_index(drop=True)


class FreightRateFeatureEngineer:
    """Build model features and smoothed target aggregates fitted per training fold.

    ``fit_transform`` creates leave-one-out target aggregates for its training rows.
    ``transform`` uses the stored training-fold aggregates and rejects target-bearing
    input, so validation-period targets cannot enter the feature calculation.
    """

    def __init__(
        self,
        smoothing: float = TARGET_AGGREGATE_SMOOTHING,
    ) -> None:
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be a finite positive value")
        self.smoothing = float(smoothing)
        self._global_sum = 0.0
        self._global_count = 0
        self._group_stats: dict[str, dict[str, tuple[float, int]]] = {}
        self._feature_names: tuple[str, ...] = ()
        self._fitted = False

    @staticmethod
    def _keys(frame: pd.DataFrame, column: str) -> pd.Series:
        return frame[column].astype("string").fillna("__missing__").astype(str)

    def _fit_aggregates(self, features: pd.DataFrame, target: np.ndarray) -> None:
        self._global_sum = float(target.sum())
        self._global_count = int(target.size)
        self._group_stats = {}
        for column in AGGREGATE_KEYS:
            keys = self._keys(features, column)
            grouped = pd.DataFrame({"key": keys, "target": target}).groupby(
                "key", sort=False
            )["target"].agg(["sum", "count"])
            self._group_stats[column] = {
                str(key): (float(row["sum"]), int(row["count"]))
                for key, row in grouped.iterrows()
            }
        self._fitted = True

    def _training_aggregate(self, features: pd.DataFrame, target: np.ndarray, column: str) -> np.ndarray:
        global_prior = (self._global_sum - target) / (self._global_count - 1)
        stats = self._group_stats[column]
        keys = self._keys(features, column)
        group_sums = np.fromiter(
            (stats[key][0] for key in keys),
            dtype=float,
            count=len(keys),
        )
        group_counts = np.fromiter(
            (stats[key][1] for key in keys),
            dtype=float,
            count=len(keys),
        )
        numerator = group_sums - target + self.smoothing * global_prior
        denominator = group_counts - 1.0 + self.smoothing
        return numerator / denominator

    def _validation_aggregate(self, features: pd.DataFrame, column: str) -> np.ndarray:
        global_mean = self._global_sum / self._global_count
        stats = self._group_stats[column]
        values = np.empty(len(features), dtype=float)
        for position, key in enumerate(self._keys(features, column)):
            group = stats.get(key)
            if group is None:
                values[position] = global_mean
            else:
                group_sum, group_count = group
                values[position] = (
                    group_sum + self.smoothing * global_mean
                ) / (group_count + self.smoothing)
        return values

    def fit(self, frame: pd.DataFrame, target: object) -> FreightRateFeatureEngineer:
        """Fit aggregate maps on one training fold without using other partitions."""
        features = _base_features(frame)
        target_values = _target_array(target, len(features))
        self._fit_aggregates(features, target_values)
        self._feature_names = tuple(
            [*features.columns, *TARGET_AGGREGATE_FEATURES.values()]
        )
        return self

    def fit_transform(self, frame: pd.DataFrame, target: object) -> pd.DataFrame:
        """Fit maps and create leave-one-out target aggregates for training rows."""
        features = _base_features(frame)
        target_values = _target_array(target, len(features))
        self._fit_aggregates(features, target_values)
        for key, output_column in TARGET_AGGREGATE_FEATURES.items():
            features[output_column] = self._training_aggregate(
                features,
                target_values,
                key,
            )
        self._feature_names = tuple(features.columns)
        return features

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply this fold's target maps to features with no target column present."""
        if not self._fitted:
            raise RuntimeError("Feature engineer must be fitted before transform")
        if TARGET_COLUMN in frame.columns:
            raise ValueError(
                f"Transform input must not contain target column {TARGET_COLUMN!r}"
            )
        features = _base_features(frame)
        for key, output_column in TARGET_AGGREGATE_FEATURES.items():
            features[output_column] = self._validation_aggregate(features, key)
        return features

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return the engineered feature names after fitting."""
        if not self._fitted:
            raise RuntimeError("Feature engineer has not been fitted")
        return self._feature_names

    def leakage_audit(self) -> dict[str, object]:
        """Describe safeguards enforced by the fit/transform interface."""
        if not self._fitted:
            raise RuntimeError("Feature engineer has not been fitted")
        return {
            "aggregate_fit_rows": self._global_count,
            "aggregate_keys": list(AGGREGATE_KEYS),
            "training_aggregates_leave_one_out": True,
            "validation_transform_requires_target_absent": True,
            "unseen_group_fallback": "training-fold global mean",
        }


def run_feature_audit(
    train_path: Path = TRAIN_PATH,
    validation_path: Path = VALIDATION_PATH,
) -> tuple[int, dict[str, object]]:
    """Audit the final-holdout feature transform using fold-only preprocessing."""
    raw_train = pd.read_csv(train_path, dtype={ID_COLUMN: "string"})
    raw_validation = pd.read_csv(validation_path, dtype={ID_COLUMN: "string"})
    plan = build_split_plan(raw_train, raw_validation)
    raw_fit = raw_train.iloc[plan.final_holdout.train_indices]
    raw_holdout = raw_train.iloc[plan.final_holdout.validation_indices]
    fit, holdout, _ = clean_data(
        raw_fit.copy(),
        raw_holdout.drop(columns=[TARGET_COLUMN]).copy(),
    )

    engineer = FreightRateFeatureEngineer()
    fit_features = engineer.fit_transform(
        fit.drop(columns=[TARGET_COLUMN]),
        np.log(fit[TARGET_COLUMN].to_numpy(dtype=float)),
    )
    holdout_features = engineer.transform(holdout)
    if len(fit_features) != len(fit) or len(holdout_features) != len(holdout):
        raise AssertionError("Feature engineering changed the number of rows")
    if TARGET_COLUMN in fit_features or TARGET_COLUMN in holdout_features:
        raise AssertionError("Target column leaked into model features")
    if ID_COLUMN in fit_features or ID_COLUMN in holdout_features:
        raise AssertionError("Identifier column leaked into model features")
    if not np.isfinite(fit_features.select_dtypes(include=[np.number]).to_numpy()).all():
        raise AssertionError("Training feature matrix contains non-finite numeric values")
    if not np.isfinite(holdout_features.select_dtypes(include=[np.number]).to_numpy()).all():
        raise AssertionError("Holdout feature matrix contains non-finite numeric values")

    audit = engineer.leakage_audit()
    print(
        f"Feature count: {len(engineer.feature_names)}; "
        f"training rows: {len(fit_features):,}; holdout rows: {len(holdout_features):,}"
    )
    print(f"Leakage audit: {audit}")
    return len(engineer.feature_names), audit


def main() -> None:
    """Run a fold-safe feature-count and target-leakage audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    args = parser.parse_args()
    run_feature_audit(args.train, args.validation)


if __name__ == "__main__":
    main()
