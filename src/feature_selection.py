"""Compare all features with univariate and recursive feature selection."""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV, SelectKBest, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_validate

from .config import RANDOM_STATE
from .models import ModelSpec
from .preprocessing import build_model_pipeline


def build_feature_selection_candidates(
    model_spec: ModelSpec,
    numeric_features: list[str],
    categorical_features: list[str],
    select_k: int = 30,
    rfecv_step: float = 0.25,
) -> dict[str, Any]:
    """Build raw-feature, SelectKBest, and RFECV pipelines.

    Selectors are placed after the fold-fitted preprocessor. RFECV is an optional,
    more expensive experiment; it uses only each outer fold's training rows.
    """
    if select_k < 1:
        raise ValueError("select_k must be at least one.")
    if not 0 < rfecv_step <= 1:
        raise ValueError("rfecv_step must be in the interval (0, 1].")

    base_arguments = {
        "estimator": model_spec.estimator,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "scale_numeric": model_spec.scale_numeric,
    }
    all_features = build_model_pipeline(**base_arguments)
    mutual_information = partial(mutual_info_regression, random_state=RANDOM_STATE)
    select_k_best = build_model_pipeline(
        **base_arguments,
        selector=SelectKBest(score_func=mutual_information, k=select_k),
    )
    rfecv_selector = RFECV(
        estimator=RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        step=rfecv_step,
        min_features_to_select=10,
        cv=KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    recursive_selection = build_model_pipeline(**base_arguments, selector=rfecv_selector)
    return {
        "All features": all_features,
        "SelectKBest (mutual information)": select_k_best,
        "RFECV (Random Forest selector)": recursive_selection,
    }


def compare_feature_selection(
    candidates: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Evaluate selection strategies on identical development folds."""
    rows: list[dict[str, Any]] = []
    for candidate_name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_splits,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        rows.append(
            {
                "feature_strategy": candidate_name,
                "cv_rmse": float(-scores["test_rmse"].mean()),
                "cv_mae": float(-scores["test_mae"].mean()),
                "cv_r2": float(scores["test_r2"].mean()),
                "mean_fit_time_seconds": float(scores["fit_time"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv_rmse", "cv_mae"]).reset_index(drop=True)


def tree_feature_importance(fitted_pipeline: Any) -> pd.DataFrame:
    """Return transformed-column importances from a fitted tree-based pipeline."""
    if "preprocess" not in fitted_pipeline.named_steps or "model" not in fitted_pipeline.named_steps:
        raise ValueError("Expected a fitted pipeline with 'preprocess' and 'model' steps.")
    estimator = fitted_pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        raise ValueError("The fitted estimator does not expose tree feature_importances_.")

    names = np.asarray(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())
    selector = fitted_pipeline.named_steps.get("select")
    if selector is not None and hasattr(selector, "get_support"):
        names = names[selector.get_support()]
    importances = np.asarray(estimator.feature_importances_)
    if len(names) != len(importances):
        raise ValueError("Transformed feature names do not match the model importance vector.")
    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def permutation_feature_importance(
    fitted_pipeline: Any,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Measure raw input-column importance on validation data, not training rows."""
    result = permutation_importance(
        fitted_pipeline,
        X_validation,
        y_validation,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_validation.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

