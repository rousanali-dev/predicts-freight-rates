"""Explore the supplied freight-rate training and validation CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
TRAIN_COLUMNS = {
    "load_id",
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
}
VALIDATION_COLUMNS = TRAIN_COLUMNS - {"posted_rate"}
RANDOM_SEED = 42


def load_inputs(train_path: Path, validation_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the minimum fields needed for this EDA."""
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)

    for label, frame, required in (
        ("training", train, TRAIN_COLUMNS),
        ("validation", validation, VALIDATION_COLUMNS),
    ):
        missing_columns = sorted(required - set(frame.columns))
        if missing_columns:
            raise ValueError(f"{label} CSV is missing required columns: {missing_columns}")
        if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
            raise ValueError(f"{label} CSV contains missing or duplicate load_id values")
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        if frame["date"].isna().any():
            raise ValueError(f"{label} CSV contains invalid dates")

    for column in ("distance", "weight", "market_index", "quote_signal", "posted_rate"):
        train[column] = pd.to_numeric(train[column], errors="coerce")
    for column in ("distance", "weight", "market_index", "quote_signal"):
        validation[column] = pd.to_numeric(validation[column], errors="coerce")

    if train["posted_rate"].isna().any():
        raise ValueError("Training CSV contains missing or non-numeric posted_rate values")
    return train, validation


def save_figure(figure: Figure, output_path: Path) -> None:
    """Save a tightly laid out figure and release its memory."""
    figure.tight_layout()
    figure.savefig(str(output_path), dpi=160, bbox_inches="tight")
    plt.close(figure)


def create_figures(train: pd.DataFrame, validation: pd.DataFrame, output_dir: Path) -> None:
    """Create reproducible EDA charts from the raw inputs without changing them."""
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(train["posted_rate"], bins=60, color="#176B78", alpha=0.85)
    axis.axvline(train["posted_rate"].median(), color="#D97925", linestyle="--", label="Median")
    axis.axvline(train["posted_rate"].mean(), color="#763A83", linestyle=":", label="Mean")
    axis.set(title="Training freight-rate distribution", xlabel="Posted rate ($)", ylabel="Loads")
    axis.legend()
    save_figure(figure, output_dir / "target_distribution.png")

    scatter = train.sample(min(6_000, len(train)), random_state=RANDOM_SEED)
    distance_bins = train.assign(
        distance_bin=pd.qcut(train["distance"], q=20, duplicates="drop")
    )
    distance_medians = distance_bins.groupby("distance_bin", observed=True)["posted_rate"].median()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(scatter["distance"], scatter["posted_rate"], s=10, alpha=0.22, color="#176B78")
    axis.plot(
        [interval.mid for interval in distance_medians.index],
        distance_medians.to_numpy(),
        color="#D97925",
        marker="o",
        linewidth=2,
        label="Distance-bin median",
    )
    axis.set(title="Posted rate versus distance", xlabel="Distance (miles)", ylabel="Posted rate ($)")
    axis.legend()
    save_figure(figure, output_dir / "rate_vs_distance.png")

    monthly = train.assign(month=train["date"].dt.to_period("M").dt.to_timestamp())
    monthly_rates = monthly.groupby("month")["posted_rate"].agg(["median", "mean"])
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(monthly_rates.index, monthly_rates["median"], marker="o", label="Median")
    axis.plot(monthly_rates.index, monthly_rates["mean"], marker=".", label="Mean")
    axis.set(
        title="Training posted rate by month",
        xlabel="Month",
        ylabel="Posted rate ($)",
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output_dir / "rate_by_month.png")

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_rates = [
        train.loc[train["date"].dt.day_name().eq(day), "posted_rate"].to_numpy()
        for day in weekday_order
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.boxplot(weekday_rates, showfliers=False)
    axis.set_xticks(range(1, len(weekday_order) + 1), weekday_order)
    axis.set(
        title="Training posted rate by day of week",
        xlabel="Day of week",
        ylabel="Posted rate ($)",
    )
    axis.tick_params(axis="x", rotation=25)
    save_figure(figure, output_dir / "rate_by_weekday.png")

    equipment_order = sorted(train["equipment"].dropna().unique())
    equipment_rates = [
        train.loc[train["equipment"].eq(equipment), "posted_rate"].to_numpy()
        for equipment in equipment_order
    ]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot(equipment_rates, showfliers=False)
    axis.set_xticks(range(1, len(equipment_order) + 1), equipment_order)
    axis.set(
        title="Training posted rate by equipment",
        xlabel="Equipment",
        ylabel="Posted rate ($)",
    )
    save_figure(figure, output_dir / "rate_by_equipment.png")

    lane_rates = (
        train.groupby(["pickup", "delivery"])["posted_rate"]
        .agg(["count", "median"])
        .nlargest(15, "count")
        .sort_values("median")
    )
    lane_labels = [f"{origin} → {destination}" for origin, destination in lane_rates.index]
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(lane_labels, lane_rates["median"], color="#176B78")
    axis.set(
        title="Median rate on the 15 most frequent training lanes",
        xlabel="Median posted rate ($)",
        ylabel="Pickup → delivery",
    )
    save_figure(figure, output_dir / "rate_by_frequent_lane.png")

    market_data = train.dropna(subset=["market_index", "posted_rate"]).copy()
    market_data["market_index_bin"] = pd.qcut(
        market_data["market_index"], q=10, duplicates="drop"
    )
    market_rates = market_data.groupby("market_index_bin", observed=True)["posted_rate"].median()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [interval.mid for interval in market_rates.index],
        market_rates.to_numpy(),
        color="#763A83",
        marker="o",
    )
    axis.set(
        title="Median posted rate by market-index decile",
        xlabel="Market index (decile midpoint)",
        ylabel="Median posted rate ($)",
    )
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output_dir / "rate_by_market_index.png")

    numeric_features = ["distance", "weight", "market_index", "quote_signal"]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, column in zip(axes.flat, numeric_features):
        axis.hist(
            train[column].dropna(),
            bins=35,
            density=True,
            alpha=0.55,
            label="Training",
            color="#176B78",
        )
        axis.hist(
            validation[column].dropna(),
            bins=35,
            density=True,
            alpha=0.45,
            label="Validation",
            color="#D97925",
        )
        axis.set(title=column.replace("_", " ").title(), ylabel="Density")
        axis.set_xlabel("Value")
        axis.legend()
    figure.suptitle("Numeric feature distributions: training vs validation", y=1.02)
    save_figure(figure, output_dir / "numeric_feature_drift.png")

    figure, axis = plt.subplots(figsize=(10, 5))
    for label, frame, color in (
        ("Training", train, "#176B78"),
        ("Validation", validation, "#D97925"),
    ):
        daily_counts = frame.groupby(frame["date"].dt.floor("D")).size()
        axis.plot(daily_counts.index, daily_counts.values, label=label, color=color, linewidth=1.3)
    axis.set(title="Loads per day by dataset", xlabel="Date", ylabel="Loads")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    save_figure(figure, output_dir / "daily_load_counts.png")

    unseen_cities = sorted(
        (set(validation["pickup"].dropna()) | set(validation["delivery"].dropna()))
        - (set(train["pickup"].dropna()) | set(train["delivery"].dropna()))
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(unseen_cities))
    pickup_counts = validation["pickup"].value_counts().reindex(unseen_cities, fill_value=0)
    delivery_counts = validation["delivery"].value_counts().reindex(unseen_cities, fill_value=0)
    axis.bar(positions - 0.2, pickup_counts, width=0.4, label="Pickup", color="#176B78")
    axis.bar(positions + 0.2, delivery_counts, width=0.4, label="Delivery", color="#D97925")
    axis.set(
        title="Validation loads in cities unseen during training",
        xlabel="City",
        ylabel="Validation loads",
        xticks=positions,
        xticklabels=unseen_cities,
    )
    axis.tick_params(axis="x", rotation=30)
    axis.legend()
    save_figure(figure, output_dir / "unseen_city_counts.png")


def print_profile(train: pd.DataFrame, validation: pd.DataFrame) -> None:
    """Print data-quality, distribution, and time coverage facts for the inputs."""
    print(f"Training shape: {train.shape}; validation shape: {validation.shape}")
    print(f"Training date range: {train['date'].min().date()} to {train['date'].max().date()}")
    print(f"Validation date range: {validation['date'].min().date()} to {validation['date'].max().date()}")
    print(f"Overlapping dates: {len(set(train['date'].dt.date) & set(validation['date'].dt.date))}")
    print(f"Duplicate training rows/IDs: {train.duplicated().sum()}/{train['load_id'].duplicated().sum()}")
    print(
        "Duplicate validation rows/IDs: "
        f"{validation.duplicated().sum()}/{validation['load_id'].duplicated().sum()}"
    )
    print("Missing values (training):")
    print(train.isna().sum().to_string())
    print("Missing values (validation):")
    print(validation.isna().sum().to_string())
    target = train["posted_rate"]
    print(
        "Target posted_rate: "
        f"min={target.min():.2f}, median={target.median():.2f}, "
        f"mean={target.mean():.2f}, max={target.max():.2f}, skew={target.skew():.3f}, "
        f"zeros={(target == 0).sum()}, negatives={(target < 0).sum()}"
    )
    print(f"Non-positive weights: training={(train['weight'] <= 0).sum()}, validation={(validation['weight'] <= 0).sum()}")
    for column in ("pickup", "delivery", "equipment"):
        unseen = set(validation[column].dropna()) - set(train[column].dropna())
        print(
            f"{column}: training categories={train[column].nunique()}, "
            f"validation categories={validation[column].nunique()}, unseen={sorted(unseen)}"
        )
    print("Training target by equipment:")
    print(train.groupby("equipment")["posted_rate"].agg(["count", "median", "mean"]).to_string())
    print("Training target by month:")
    print(
        train.assign(month=train["date"].dt.to_period("M").astype(str))
        .groupby("month")["posted_rate"]
        .agg(["count", "median", "mean"])
        .to_string()
    )
    print(
        "Numeric means (training vs validation): "
        + "; ".join(
            f"{column}={train[column].mean():.3f}/{validation[column].mean():.3f}"
            for column in ("distance", "weight", "market_index", "quote_signal")
        )
    )


def main() -> None:
    """Run the focused EDA and save figures under outputs/figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train_test.csv")
    parser.add_argument("--validation", type=Path, default=ROOT / "data" / "validation.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()

    train, validation = load_inputs(args.train, args.validation)
    print_profile(train, validation)
    create_figures(train, validation, args.output_dir)
    print(f"Created 10 EDA figures in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
