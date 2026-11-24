"""Create row-level residuals and segment-level error summaries."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def create_prediction_error_table(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: Sequence[float],
) -> pd.DataFrame:
    """Build requested prediction/residual columns aligned to the test examples."""
    if len(X_test) != len(y_test) or len(y_test) != len(predictions):
        raise ValueError("X_test, y_test, and predictions must have equal row counts.")

    errors = X_test.reset_index(drop=True).copy()
    errors["actual_price"] = pd.to_numeric(y_test.reset_index(drop=True), errors="coerce")
    errors["predicted_price"] = np.asarray(predictions, dtype=float)
    errors["residual"] = errors["actual_price"] - errors["predicted_price"]
    errors["absolute_error"] = errors["residual"].abs()
    # Percentage error is undefined for zero actual price; cleaning should have
    # removed such targets, but keep the guard explicit for reuse with other data.
    errors["percentage_error"] = np.where(
        errors["actual_price"] > 0,
        errors["absolute_error"] / errors["actual_price"] * 100,
        np.nan,
    )
    return errors


def summarize_errors_by_segment(
    error_table: pd.DataFrame,
    segment_columns: Sequence[str] = (
        "car_age",
        "km_driven",
        "actual_price",
        "brand_token_proxy",
        "fuel_type",
        "transmission",
        "city",
    ),
) -> dict[str, pd.DataFrame]:
    """Aggregate errors by useful vehicle segments; preserve small groups as counts."""
    required = {"actual_price", "predicted_price", "absolute_error", "percentage_error"}
    missing = sorted(required - set(error_table.columns))
    if missing:
        raise ValueError(f"Error table is missing required columns: {missing}")

    grouped = error_table.copy()
    # Quantile buckets make mileage and price groups data-driven instead of hard-coding
    # thresholds that may not fit a later Cars24 scrape.
    if "car_age" in grouped.columns:
        grouped["car_age_range"] = pd.cut(
            grouped["car_age"],
            bins=[-np.inf, 3, 7, 12, np.inf],
            labels=["0-3 years", "4-7 years", "8-12 years", "13+ years"],
        )
    if "km_driven" in grouped.columns:
        grouped["mileage_range"] = pd.qcut(
            grouped["km_driven"],
            q=4,
            duplicates="drop",
        )
    if "actual_price" in grouped.columns:
        grouped["price_range"] = pd.qcut(
            grouped["actual_price"],
            q=4,
            duplicates="drop",
        )

    requested_to_created = {
        "car_age": "car_age_range",
        "km_driven": "mileage_range",
        "actual_price": "price_range",
    }
    summaries: dict[str, pd.DataFrame] = {}
    for requested_column in segment_columns:
        group_column = requested_to_created.get(requested_column, requested_column)
        if group_column not in grouped.columns:
            continue
        summary = (
            grouped.groupby(group_column, dropna=False, observed=True)
            .agg(
                rows=("actual_price", "size"),
                mae=("absolute_error", "mean"),
                rmse=("residual", lambda values: float(np.sqrt(np.mean(np.square(values))))),
                mean_percentage_error=("percentage_error", "mean"),
                mean_residual=("residual", "mean"),
            )
            .reset_index()
            .rename(columns={group_column: "segment"})
            .sort_values("rows", ascending=False)
            .reset_index(drop=True)
        )
        summaries[requested_column] = summary
    return summaries

