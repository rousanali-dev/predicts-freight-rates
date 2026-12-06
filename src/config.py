"""Shared paths and data-contract constants for the freight-rate pipeline."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = ROOT_DIR / "models"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
VALIDATION_TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_INPUT_PATH = DATA_DIR / "december-chart-inputs.csv"
DECEMBER_PREDICTIONS_PATH = OUTPUTS_DIR / "december_predictions.csv"
DECEMBER_CHART_PATH = OUTPUTS_DIR / "december_chart.png"
SCORER_RESULTS_DIR = ROOT_DIR / "scorer_results"
SUBMISSION_PATH = ROOT_DIR / "validation_predictions.csv"
SUBMISSION_COPY_PATH = OUTPUTS_DIR / "validation_predictions.csv"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.pkl"
FEATURE_PIPELINE_PATH = MODELS_DIR / "feature_pipeline.pkl"
TRAIN_CLEAN_PATH = PROCESSED_DIR / "train_clean.csv"
VALIDATION_CLEAN_PATH = PROCESSED_DIR / "validation_clean.csv"
DATA_QUALITY_LOG_PATH = OUTPUTS_DIR / "data_quality_log.csv"

RANDOM_SEED = 42
N_CV_FOLDS = 3
TARGET_AGGREGATE_SMOOTHING = 20.0
ID_COLUMN = "load_id"
DATE_COLUMN = "date"
TARGET_COLUMN = "posted_rate"
CATEGORICAL_COLUMNS = ("pickup", "delivery", "equipment")
CITY_COLUMNS = ("pickup", "delivery")
NUMERIC_FEATURE_COLUMNS = (
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
)
OUTLIER_CLIP_COLUMNS = ("distance", "weight")

# Keys and values are normalized before matching. Populate only from verified data aliases.
CITY_ALIASES: dict[str, str] = {}
