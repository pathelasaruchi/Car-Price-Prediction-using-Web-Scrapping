"""Shared paths and reproducible settings for the project."""

from pathlib import Path


# Resolve paths from this file so commands work from the project folder or its parent.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "gurgaon_cars.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

# This is the data collection year for the current CSV, not the computer's current year.
# Update it when training on a newly collected snapshot.
REFERENCE_YEAR = 2026

# These are the source columns observed in gurgaon_cars.csv.
TARGET_COLUMN = "price"
REQUIRED_SOURCE_COLUMNS = (
    "car_name",
    "year",
    "km_driven",
    "fuel_type",
    "transmission",
    "city",
    TARGET_COLUMN,
)
OPTIONAL_IDENTIFIER_COLUMNS = ("url",)

# The target must never be included in this feature list.
NUMERIC_FEATURES = ("year", "km_driven", "car_age", "km_per_year")
CATEGORICAL_FEATURES = (
    "car_name",
    "brand_token_proxy",
    "brand_model_prefix_proxy",
    "fuel_type",
    "transmission",
)
GROUP_COLUMN = "car_name_group"

# Keep the final test rows separate from every development/CV operation.
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5
REPEATED_CV_REPEATS = 3
TUNING_CV_FOLDS = 3
OPTUNA_TRIALS = 20
OUTLIER_IQR_MULTIPLIER = 1.5

