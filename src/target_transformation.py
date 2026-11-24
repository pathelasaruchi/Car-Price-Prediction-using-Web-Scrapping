"""Evaluate a log1p(price) experiment with predictions returned in INR."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_validate

from .evaluation import SCORING


def build_log_target_estimator(pipeline: Any) -> TransformedTargetRegressor:
    """Wrap a complete feature pipeline so inverse predictions use expm1."""
    return TransformedTargetRegressor(
        regressor=deepcopy(pipeline),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def compare_target_scales(
    original_scale_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Compare original-price and log1p-price training using original-scale metrics."""
    if (y_train <= 0).any():
        raise ValueError("log1p(price) requires strictly positive training prices.")

    candidates = {
        "Original target": deepcopy(original_scale_pipeline),
        "log1p target": build_log_target_estimator(original_scale_pipeline),
    }
    rows: list[dict[str, float | str]] = []
    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        rows.append(
            {
                "target_scale": name,
                "cv_rmse": float(-scores["test_rmse"].mean()),
                "cv_mae": float(-scores["test_mae"].mean()),
                "cv_r2": float(scores["test_r2"].mean()),
                "cv_mape_percent": float(-scores["test_mape"].mean() * 100),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv_rmse", "cv_mae"]).reset_index(drop=True)

