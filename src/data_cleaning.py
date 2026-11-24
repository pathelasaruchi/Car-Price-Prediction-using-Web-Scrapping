"""Validate and clean the columns that actually exist in the Cars24 CSV."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import (
    OUTLIER_IQR_MULTIPLIER,
    REFERENCE_YEAR,
    REQUIRED_SOURCE_COLUMNS,
    TARGET_COLUMN,
)


def _normalize_category(series: pd.Series, aliases: dict[str, str] | None = None) -> pd.Series:
    """Trim categories, normalize case, and map known spelling variants."""
    aliases = aliases or {}
    values = series.astype("string").str.strip()
    values = values.mask(values.eq(""), pd.NA)

    def canonicalize(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        folded = str(value).casefold()
        return aliases.get(folded, str(value).title())

    return values.map(canonicalize).astype("string")


def _iqr_outlier_summary(series: pd.Series) -> dict[str, float | int]:
    """Count potential IQR outliers without removing or changing any observations."""
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"count": 0, "lower_fence": float("nan"), "upper_fence": float("nan")}

    first_quartile = float(values.quantile(0.25))
    third_quartile = float(values.quantile(0.75))
    interquartile_range = third_quartile - first_quartile
    lower_fence = first_quartile - OUTLIER_IQR_MULTIPLIER * interquartile_range
    upper_fence = third_quartile + OUTLIER_IQR_MULTIPLIER * interquartile_range
    count = int(((values < lower_fence) | (values > upper_fence)).sum())
    return {"count": count, "lower_fence": lower_fence, "upper_fence": upper_fence}


def validate_and_clean_data(
    source_dataframe: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a cleaned copy and a transparent audit report.

    Required price labels with missing, non-numeric, or non-positive values cannot
    train a regression model and are removed. Invalid year/mileage values become
    missing so the model's training-only imputer can handle them. IQR outliers are
    reported but deliberately retained.
    """
    missing_columns = sorted(set(REQUIRED_SOURCE_COLUMNS) - set(source_dataframe.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required source columns: {missing_columns}")
    if source_dataframe.empty:
        raise ValueError("The source CSV contains no rows.")

    cleaned = source_dataframe.copy()
    audit: dict[str, Any] = {
        "rows_before_cleaning": int(len(cleaned)),
        "columns_in_source": list(cleaned.columns),
        "source_dtypes": {column: str(dtype) for column, dtype in cleaned.dtypes.items()},
        "invalid_numeric_values": {},
        "impossible_values": {},
        "outlier_summary": {},
        "category_normalization_changes": {},
    }

    # Normalize text without changing the source CSV; normalization also makes
    # whitespace/case-only category variants consistent for modeling.
    original_car_names = cleaned["car_name"].astype("string")
    cleaned["car_name"] = (
        cleaned["car_name"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    )
    cleaned["car_name"] = cleaned["car_name"].mask(cleaned["car_name"].eq(""), pd.NA)
    audit["category_normalization_changes"]["car_name"] = int(
        original_car_names.fillna("__MISSING__").ne(cleaned["car_name"].fillna("__MISSING__")).sum()
    )
    category_aliases = {
        "fuel_type": {
            "cng": "CNG",
            "compressed natural gas": "CNG",
            "lpg": "LPG",
            "ev": "Electric",
        },
        "transmission": {},
        "city": {},
    }
    for column, aliases in category_aliases.items():
        original_values = cleaned[column].astype("string")
        cleaned[column] = _normalize_category(cleaned[column], aliases=aliases)
        audit["category_normalization_changes"][column] = int(
            original_values.fillna("__MISSING__")
            .ne(cleaned[column].fillna("__MISSING__"))
            .sum()
        )

    # Convert numeric text explicitly and record conversion failures for review.
    for column in ("year", "km_driven", TARGET_COLUMN):
        original_nonmissing = cleaned[column].notna()
        converted = pd.to_numeric(cleaned[column], errors="coerce")
        failed_conversion = original_nonmissing & converted.isna()
        audit["invalid_numeric_values"][column] = int(failed_conversion.sum())
        cleaned[column] = converted.astype("float64")

    # Remove only exact duplicate rows. Repeated URLs are reported separately
    # because conflicting duplicate listings should be reviewed, not guessed away.
    exact_duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()
    audit["exact_duplicate_rows_removed"] = exact_duplicate_count
    if "url" in cleaned.columns:
        nonblank_urls = cleaned["url"].astype("string").str.strip()
        audit["repeated_listing_urls"] = int(
            nonblank_urls[nonblank_urls.notna() & nonblank_urls.ne("")].duplicated().sum()
        )
    else:
        audit["repeated_listing_urls"] = 0

    # Flag impossible domain values. The upper year bound is tied to the known
    # collection year so future-dated or malformed years do not create negative age.
    impossible_year = cleaned["year"].notna() & (
        (cleaned["year"] < 1886) | (cleaned["year"] > reference_year + 1)
    )
    impossible_mileage = cleaned["km_driven"].notna() & (cleaned["km_driven"] < 0)
    impossible_price = cleaned[TARGET_COLUMN].notna() & (cleaned[TARGET_COLUMN] <= 0)
    audit["impossible_values"] = {
        "year": int(impossible_year.sum()),
        "km_driven": int(impossible_mileage.sum()),
        TARGET_COLUMN: int(impossible_price.sum()),
    }
    cleaned.loc[impossible_year, "year"] = np.nan
    cleaned.loc[impossible_mileage, "km_driven"] = np.nan
    cleaned.loc[impossible_price, TARGET_COLUMN] = np.nan

    # Record possible outliers before deciding whether any special treatment is
    # justified. Unusually expensive or high-mileage cars are not automatically errors.
    for column in ("year", "km_driven", TARGET_COLUMN):
        audit["outlier_summary"][column] = _iqr_outlier_summary(cleaned[column])

    # A missing target cannot be imputed from the target itself; exclude those rows.
    rows_before_target_filter = len(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    audit["rows_removed_for_invalid_or_missing_target"] = int(
        rows_before_target_filter - len(cleaned)
    )
    audit["rows_after_cleaning"] = int(len(cleaned))
    audit["dtypes_after_cleaning"] = {column: str(dtype) for column, dtype in cleaned.dtypes.items()}
    audit["normalized_category_values"] = {
        column: sorted(cleaned[column].dropna().astype(str).unique().tolist())
        for column in ("fuel_type", "transmission", "city")
    }
    audit["missing_values_after_cleaning"] = {
        column: int(count) for column, count in cleaned.isna().sum().items()
    }
    return cleaned, audit

