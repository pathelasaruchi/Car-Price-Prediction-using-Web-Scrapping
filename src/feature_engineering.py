"""Create model features from the finalized CSV schema."""

from __future__ import annotations

import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    GROUP_COLUMN,
    NUMERIC_FEATURES,
    REFERENCE_YEAR,
    TARGET_COLUMN,
)


def engineer_features(
    cleaned_dataframe: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> pd.DataFrame:
    """Add deterministic features while retaining the original columns.

    `brand_token_proxy` and `brand_model_prefix_proxy` are title-based approximations,
    not authoritative brand/model fields. The CSV has no separate brand, variant,
    owner, engine, power, torque, or seats columns, so those values are not invented.
    """
    required = {"car_name", "year", "km_driven", TARGET_COLUMN}
    missing = sorted(required - set(cleaned_dataframe.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}")

    featured = cleaned_dataframe.copy()
    title = featured["car_name"].astype("string").str.strip()
    tokens = title.str.split()

    # Approximate brand/model tokens from the first words of the scraped title.
    # These are evaluated as optional proxies because some manufacturers use
    # multi-word names and title formatting is not a guaranteed schema.
    featured["brand_token_proxy"] = tokens.str[0].str.title().astype("string")
    featured["brand_model_prefix_proxy"] = (
        tokens.str[:2].str.join(" ").str.title().astype("string")
    )

    # Keep an exact normalized title key for grouping repeated listing titles in CV.
    # It is deliberately excluded from model features to avoid leaking group identity.
    featured[GROUP_COLUMN] = title.str.casefold()

    # Use the scrape/reference year, not the machine's current year, so retraining
    # later does not silently change every vehicle's age.
    numeric_year = pd.to_numeric(featured["year"], errors="coerce")
    numeric_mileage = pd.to_numeric(featured["km_driven"], errors="coerce")
    featured["car_age"] = (reference_year - numeric_year).clip(lower=0)

    # Same-year listings have age zero, so their annualized mileage is undefined.
    # Leave it missing for the training-fold imputer rather than dividing by zero.
    positive_age = featured["car_age"].where(featured["car_age"] > 0)
    featured["km_per_year"] = numeric_mileage / positive_age
    return featured


def get_model_feature_columns(
    dataframe: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """Return available feature columns grouped by type, excluding target/IDs."""
    categorical = [column for column in CATEGORICAL_FEATURES if column in dataframe.columns]
    numerical = [column for column in NUMERIC_FEATURES if column in dataframe.columns]
    features = categorical + numerical
    if not features:
        raise ValueError("No model features are available after feature engineering.")
    if TARGET_COLUMN in features:
        raise ValueError("Target leakage: price must not appear in the feature list.")
    return features, categorical, numerical

