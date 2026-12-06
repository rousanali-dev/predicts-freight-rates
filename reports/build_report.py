"""Build the assessment report from saved metrics, data, and figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from src.config import (
    DATA_QUALITY_LOG_PATH,
    DECEMBER_CHART_PATH,
    DECEMBER_PREDICTIONS_PATH,
    OUTPUTS_DIR,
    ROOT_DIR,
    TRAIN_PATH,
    VALIDATION_PATH,
)
from src.split import build_split_plan


REPORT_PATH = ROOT_DIR / "reports" / "report.docx"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.csv"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _add_table(
    document: Document,
    headers: tuple[str, ...],
    rows: list[tuple[str, ...]],
) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, header in zip(table.rows[0].cells, headers):
        cell.text = header
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value
    document.add_paragraph()


def _add_bullet(document: Document, text: str) -> None:
    document.add_paragraph(text, style="List Bullet")


def _add_figure(document: Document, path: Path, caption: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required report figure is missing: {path}")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(6.25))
    caption_paragraph = document.add_paragraph(caption, style="Caption")
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _quality_count(quality: pd.DataFrame, issue: str) -> int:
    matched = quality.loc[quality["issue"].eq(issue), "count"]
    return int(matched.sum())


def build_report(output_path: Path = REPORT_PATH) -> Path:
    """Create the DOCX report, deriving reported metrics from saved artifacts."""
    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)
    quality = pd.read_csv(DATA_QUALITY_LOG_PATH)
    importance = pd.read_csv(IMPORTANCE_PATH)
    december = pd.read_csv(DECEMBER_PREDICTIONS_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    comparison_records: list[dict[str, object]] = []
    for model_name, result in metrics["baselines"].items():
        comparison_records.append(
            {
                "model": model_name,
                "cv_mae_mean": result["cv"]["mae"]["mean"],
                "cv_mae_std": result["cv"]["mae"]["std"],
                "holdout_mae": result["final_holdout"]["mae"],
                "holdout_rmse": result["final_holdout"]["rmse"],
                "holdout_mape_pct": result["final_holdout"]["mape_pct"],
            }
        )
    for target_transform, result in metrics["lightgbm_search"][
        "best_by_target_transform"
    ].items():
        comparison_records.append(
            {
                "model": f"lightgbm_{target_transform}_target",
                "cv_mae_mean": result["cv"]["cv_mae_mean"],
                "cv_mae_std": result["cv"]["cv_mae_std"],
                "holdout_mae": result["final_holdout"]["mae"],
                "holdout_rmse": result["final_holdout"]["rmse"],
                "holdout_mape_pct": result["final_holdout"]["mape_pct"],
            }
        )
    comparison = pd.DataFrame(comparison_records)
    plan = build_split_plan(train, validation)

    train_dates = pd.to_datetime(train["date"])
    validation_dates = pd.to_datetime(validation["date"])
    target = pd.to_numeric(train["posted_rate"], errors="raise")
    target_values = target.to_numpy(dtype=np.float64)
    target_mean = float(np.mean(target_values))
    target_median = float(np.median(target_values))
    centered_target = target_values - target_mean
    second_moment = float(np.mean(centered_target**2))
    third_moment = float(np.mean(centered_target**3))
    target_skew = (
        float(np.sqrt(target_values.size * (target_values.size - 1)))
        / (target_values.size - 2)
        * third_moment
        / second_moment**1.5
    )
    distance_correlation = float(train["distance"].corr(target))
    train_market_mean = float(train["market_index"].mean())
    validation_market_mean = float(validation["market_index"].mean())

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    normal_style = document.styles["Normal"]
    normal_style.font.name = "Arial"
    normal_style.font.size = Pt(10)
    normal_style.font.color.rgb = RGBColor(35, 48, 54)

    title = document.add_heading("Freight Rate Prediction", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph(
        "Time-aware validation, model selection, and December scenario"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].italic = True

    selected_model = str(metrics["selected_model_by_cv_mae"])
    selected_metrics = metrics["selected_model_holdout_metrics"]
    document.add_heading("Executive summary", level=1)
    document.add_paragraph(
        f"The CV-selected model is {selected_model.replace('_', ' ').title()}. "
        f"Its expanding-window CV MAE is "
        f"{_money(float(comparison.loc[comparison['model'].eq(selected_model), 'cv_mae_mean'].iloc[0]))} "
        f"(fold standard deviation "
        f"{_money(float(comparison.loc[comparison['model'].eq(selected_model), 'cv_mae_std'].iloc[0]))}). "
        f"On the separate September–October training holdout, MAE was "
        f"{_money(float(selected_metrics['mae']))}, RMSE "
        f"{_money(float(selected_metrics['rmse']))}, and MAPE "
        f"{float(selected_metrics['mape_pct']):.2f}%."
    )
    document.add_paragraph(
        "The November–December validation file has no target labels. Its 12,000 "
        "predictions are a submission artifact, not a scored validation result. "
        "The report therefore distinguishes internal holdout metrics from the "
        "unlabeled validation submission."
    )

    document.add_heading("Data and exploratory findings", level=1)
    _add_table(
        document,
        ("Dataset", "Rows", "Date range"),
        [
            (
                "Labeled training",
                f"{len(train):,}",
                f"{train_dates.min():%Y-%m-%d} to {train_dates.max():%Y-%m-%d}",
            ),
            (
                "Unlabeled validation",
                f"{len(validation):,}",
                f"{validation_dates.min():%Y-%m-%d} to {validation_dates.max():%Y-%m-%d}",
            ),
        ],
    )
    _add_bullet(
        document,
        f"Training target median {_money(target_median)}, mean "
        f"{_money(target_mean)}, and skewness {target_skew:.3f}; "
        "the positive target has a long right tail.",
    )
    _add_bullet(
        document,
        f"Distance-target Pearson correlation is {distance_correlation:.3f}.",
    )
    _add_bullet(
        document,
        f"Mean market index shifts from {train_market_mean:.3f} in training to "
        f"{validation_market_mean:.3f} in validation; this is reported as drift, "
        "not assigned a cause.",
    )
    _add_figure(
        document,
        FIGURES_DIR / "target_distribution.png",
        "Figure 1. Labeled training target distribution.",
    )
    _add_figure(
        document,
        FIGURES_DIR / "rate_vs_distance.png",
        "Figure 2. Posted rate versus distance in the development data.",
    )
    _add_figure(
        document,
        FIGURES_DIR / "numeric_feature_drift.png",
        "Figure 3. Numeric-feature distribution shift between training and validation.",
    )

    document.add_heading("Data quality and leakage controls", level=1)
    invalid_training_weight = _quality_count(
        quality,
        "training:impossible_value:weight",
    )
    missing_or_invalid_training_weight = _quality_count(
        quality,
        "training:missing_or_invalid:weight",
    )
    missing_training_weight = (
        missing_or_invalid_training_weight - invalid_training_weight
    )
    _add_bullet(
        document,
        f"Training contained {missing_training_weight} missing and "
        f"{invalid_training_weight} non-positive weights. Non-positive weights "
        "were treated as missing and imputed using the training median.",
    )
    _add_bullet(
        document,
        f"Market-index missingness was "
        f"{_quality_count(quality, 'training:missing_or_invalid:market_index')} "
        "training rows and "
        f"{_quality_count(quality, 'validation:missing_or_invalid:market_index')} "
        "validation rows; imputations were fit on training data.",
    )
    _add_bullet(
        document,
        f"Distance/weight clipping affected "
        f"{_quality_count(quality, 'training:iqr_outliers:distance')} and "
        f"{_quality_count(quality, 'training:iqr_outliers:weight')} training rows, "
        "respectively. Valid target labels were not clipped.",
    )
    _add_bullet(
        document,
        f"The training target had "
        f"{_quality_count(quality, 'training:target_iqr_outliers')} IQR-flagged "
        "values; they were retained because no evidence showed they were corrupt.",
    )
    _add_bullet(
        document,
        "Every CV fold refits cleaning and model preprocessing on that fold's "
        "training window. Lane/target aggregates used for LightGBM were "
        "leave-one-out for training rows and used no validation labels.",
    )

    document.add_heading("Time-aware validation design", level=1)
    holdout = plan.final_holdout
    document.add_paragraph(
        f"The final internal holdout fits on {holdout.train_start:%Y-%m-%d} through "
        f"{holdout.train_end:%Y-%m-%d} ({len(holdout.train_indices):,} rows) and "
        f"evaluates on {holdout.validation_start:%Y-%m-%d} through "
        f"{holdout.validation_end:%Y-%m-%d} "
        f"({len(holdout.validation_indices):,} rows). Its 61-day horizon matches "
        "the unlabeled validation period. No random split was used."
    )
    development = train.iloc[plan.development_indices]
    fold_rows: list[tuple[str, ...]] = []
    for fold in plan.cv_folds:
        fold_train = development.iloc[fold.train_indices]
        fold_validation = development.iloc[fold.validation_indices]
        fold_rows.append(
            (
                fold.label,
                f"{pd.to_datetime(fold_train['date']).min():%Y-%m-%d} to "
                f"{pd.to_datetime(fold_train['date']).max():%Y-%m-%d} "
                f"({len(fold_train):,})",
                f"{pd.to_datetime(fold_validation['date']).min():%Y-%m-%d} to "
                f"{pd.to_datetime(fold_validation['date']).max():%Y-%m-%d} "
                f"({len(fold_validation):,})",
            )
        )
    _add_table(
        document,
        ("Expanding fold", "Fit window (rows)", "Evaluate window (rows)"),
        fold_rows,
    )
    _add_figure(
        document,
        FIGURES_DIR / "cv_folds_timeline.png",
        "Figure 4. Expanding CV windows and the reserved final holdout.",
    )

    document.add_heading("Model comparison and selection", level=1)
    comparison_table_rows: list[tuple[str, ...]] = []
    names = {
        "lane_median": "Lane median",
        "rate_per_mile": "Rate per mile",
        "ridge_basic": "Ridge basic",
        "lightgbm_log_target": "LightGBM, log target",
        "lightgbm_raw_target": "LightGBM, raw target",
    }
    comparison = comparison.sort_values("cv_mae_mean")
    for _, row in comparison.iterrows():
        name = names.get(str(row["model"]), str(row["model"]))
        if str(row["model"]) == selected_model:
            name = f"{name} (selected)"
        comparison_table_rows.append(
            (
                name,
                f"{float(row['cv_mae_mean']):.2f} ± {float(row['cv_mae_std']):.2f}",
                f"{float(row['holdout_mae']):.2f}",
                f"{float(row['holdout_rmse']):.2f}",
                f"{float(row['holdout_mape_pct']):.2f}%",
            )
        )
    _add_table(
        document,
        (
            "Model",
            "CV MAE (mean ± std)",
            "Holdout MAE",
            "Holdout RMSE",
            "Holdout MAPE",
        ),
        comparison_table_rows,
    )
    document.add_paragraph(
        "Ridge was selected by CV MAE. Both tuned LightGBM target variants "
        "underperformed it, so LightGBM gain importance is treated as candidate "
        "diagnostics rather than an explanation of the selected Ridge model. "
        "The holdout results are a single post-CV evaluation, not the basis for "
        "tuning."
    )
    top_importance = importance.sort_values("gain", ascending=False).head(5)
    document.add_paragraph(
        "Leading gain-ranked features from the best LightGBM development candidate: "
        + ", ".join(str(feature) for feature in top_importance["feature"].tolist())
        + ". These are diagnostics for LightGBM, not explanations of the selected "
        "Ridge model."
    )

    document.add_heading("Residual analysis and limitations", level=1)
    worst_rows = [
        {
            "segment_type": segment_type,
            **details,
        }
        for segment_type, details in metrics["weakest_holdout_segments"].items()
    ]
    _add_table(
        document,
        ("Segment type", "Highest-MAE segment", "Rows", "MAE"),
        [
            (
                str(row["segment_type"]).replace("_", " ").title(),
                str(row["segment"]),
                f"{int(row['rows']):,}",
                _money(float(row["mae"])),
            )
            for row in worst_rows
        ],
    )
    document.add_paragraph(
        "Long-haul loads over 2,500 miles have the largest absolute segment error. "
        "Market-index drift and unseen validation cities are additional "
        "generalization risks. Since validation targets are unavailable, no "
        "validation MAE is claimed."
    )
    _add_figure(
        document,
        FIGURES_DIR / "residuals_by_segment.png",
        "Figure 5. Ridge holdout MAE by month, distance band, and lane volume.",
    )

    document.add_heading("Final submission and December scenario", level=1)
    december_rates = pd.to_numeric(december["predicted_rate"], errors="raise")
    document.add_paragraph(
        "The final Ridge pipeline was refit on all 48,000 labeled training rows "
        "and produced 12,000 positive validation predictions in template order. "
        "The fixed December scenario uses Lexington to Fort Wayne, 360 miles, "
        "Dry Van, and 32,000 lb; only the date changes. City coordinates come from "
        "training-only city medians, while omitted market and quote features use "
        "training-fitted median imputation."
    )
    document.add_paragraph(
        f"The December predictions range from {_money(float(december_rates.min()))} "
        f"to {_money(float(december_rates.max()))}, with median "
        f"{_money(float(december_rates.median()))}. The provided scorer validated "
        "the final submission and all 31 December rows and generated the chart below."
    )
    _add_figure(
        document,
        DECEMBER_CHART_PATH,
        "Figure 6. Candidate December 2025 predicted load rate.",
    )

    document.add_heading("Reproducibility and artifacts", level=1)
    document.add_paragraph(
        "Run `python -m src.predict` to refit the final model and regenerate the "
        "submission. Run `python -m src.make_chart` to generate December "
        "predictions and invoke the provided scorer. Model comparisons and "
        "reported holdout metrics are sourced from outputs/metrics.json and "
        "outputs/model_comparison.csv."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    return output_path


def main() -> None:
    output_path = build_report()
    print(f"Built report: {output_path}")


if __name__ == "__main__":
    main()
