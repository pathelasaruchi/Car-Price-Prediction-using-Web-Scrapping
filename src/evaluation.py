"""Cross-validation, model comparison, and untouched holdout evaluation."""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_validate

from .models import ModelSpec
from .preprocessing import build_model_pipeline


SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "mape": "neg_mean_absolute_percentage_error",
}


def _mean_and_std(values: np.ndarray) -> tuple[float, float]:
    """Return stable summaries even when a caller provides only one fold."""
    standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(np.mean(values)), standard_deviation


def evaluate_baselines(
    model_specs: dict[str, ModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Compare baseline models using the same development-only folds."""
    if not cv_splits:
        raise ValueError("At least one cross-validation split is required.")

    rows: list[dict[str, Any]] = []
    for model_name, model_spec in model_specs.items():
        # A fresh pipeline is constructed for every candidate. cross_validate clones
        # it per fold, so each fold independently fits imputers, scalers, and encoders.
        pipeline = build_model_pipeline(
            deepcopy(model_spec.estimator),
            numeric_features,
            categorical_features,
            scale_numeric=model_spec.scale_numeric,
        )
        started = perf_counter()
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_splits,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        elapsed = perf_counter() - started

        # sklearn negates loss scorers so higher is always better. Convert error
        # metrics back to positive values before presenting results to learners.
        fold_mae = -scores["test_mae"]
        fold_rmse = -scores["test_rmse"]
        fold_mape_percent = -scores["test_mape"] * 100
        mean_mae, std_mae = _mean_and_std(fold_mae)
        mean_rmse, std_rmse = _mean_and_std(fold_rmse)
        mean_r2, std_r2 = _mean_and_std(scores["test_r2"])
        mean_mape, std_mape = _mean_and_std(fold_mape_percent)

        rows.append(
            {
                "model": model_name,
                "cv_mae": mean_mae,
                "cv_mae_std": std_mae,
                "cv_rmse": mean_rmse,
                "cv_rmse_std": std_rmse,
                "cv_r2": mean_r2,
                "cv_r2_std": std_r2,
                "cv_mape_percent": mean_mape,
                "cv_mape_std_percent": std_mape,
                "cv_fit_time_seconds_per_fold": float(np.mean(scores["fit_time"])),
                "cv_total_time_seconds": elapsed,
            }
        )

    return pd.DataFrame(rows).sort_values(["cv_rmse", "cv_mae"]).reset_index(drop=True)


def compare_cv_strategies(
    model_name: str,
    model_spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    cv_strategies: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> pd.DataFrame:
    """Compare KFold, RepeatedKFold, and GroupKFold for one candidate model."""
    rows: list[dict[str, Any]] = []
    for strategy_name, splits in cv_strategies.items():
        pipeline = build_model_pipeline(
            deepcopy(model_spec.estimator),
            numeric_features,
            categorical_features,
            scale_numeric=model_spec.scale_numeric,
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=splits,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        rmse_mean, rmse_std = _mean_and_std(-scores["test_rmse"])
        mae_mean, mae_std = _mean_and_std(-scores["test_mae"])
        r2_mean, r2_std = _mean_and_std(scores["test_r2"])
        rows.append(
            {
                "model": model_name,
                "cv_strategy": strategy_name,
                "fold_count": len(splits),
                "cv_rmse": rmse_mean,
                "cv_rmse_std": rmse_std,
                "cv_mae": mae_mean,
                "cv_mae_std": mae_std,
                "cv_r2": r2_mean,
                "cv_r2_std": r2_std,
            }
        )
    return pd.DataFrame(rows)


def select_top_models(
    comparison: pd.DataFrame,
    count: int = 3,
) -> pd.DataFrame:
    """Rank by both CV RMSE and MAE; R-squared is reported, not the sole selector."""
    required = {"model", "cv_rmse", "cv_mae"}
    missing = sorted(required - set(comparison.columns))
    if missing:
        raise ValueError(f"Comparison table is missing ranking columns: {missing}")
    return comparison.sort_values(["cv_rmse", "cv_mae"]).head(count).reset_index(drop=True)


def evaluate_pipeline_cv(
    model_name: str,
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Score one preconfigured pipeline on shared folds for experiment tables."""
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv_splits,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )
    return {
        "model": model_name,
        "cv_mae": float(-scores["test_mae"].mean()),
        "cv_rmse": float(-scores["test_rmse"].mean()),
        "cv_r2": float(scores["test_r2"].mean()),
        "cv_mape_percent": float(-scores["test_mape"].mean() * 100),
        "cv_fit_time_seconds_per_fold": float(scores["fit_time"].mean()),
    }


def evaluate_holdout(
    fitted_candidate: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[Any, dict[str, float]]:
    """Fit once on all development rows and score the untouched final test rows."""
    if len(X_test) == 0:
        raise ValueError("The final test set is empty.")
    if (y_test <= 0).any():
        raise ValueError("MAPE requires strictly positive actual prices.")

    fit_started = perf_counter()
    fitted_candidate.fit(X_train, y_train)
    training_seconds = perf_counter() - fit_started

    inference_started = perf_counter()
    predictions = fitted_candidate.predict(X_test)
    inference_seconds_per_row = (perf_counter() - inference_started) / len(X_test)

    metrics = {
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "test_r2": float(r2_score(y_test, predictions)),
        "test_mape_percent": float(mean_absolute_percentage_error(y_test, predictions) * 100),
        "training_time_seconds": training_seconds,
        "inference_time_seconds_per_row": inference_seconds_per_row,
    }
    return fitted_candidate, metrics

