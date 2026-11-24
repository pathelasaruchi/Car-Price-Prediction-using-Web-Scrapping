"""Build voting and stacking regressors from selected development candidates."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from .config import RANDOM_STATE


def inverse_rmse_weights(cv_rmse_by_model: dict[str, float]) -> list[float]:
    """Convert development CV RMSE values to normalized inverse-error weights."""
    if not cv_rmse_by_model or any(value <= 0 for value in cv_rmse_by_model.values()):
        raise ValueError("Provide positive CV RMSE values for every ensemble member.")
    inverse_errors = np.asarray([1.0 / value for value in cv_rmse_by_model.values()])
    normalized = inverse_errors / inverse_errors.sum()
    return normalized.tolist()


def build_voting_regressor(
    fitted_candidate_pipelines: dict[str, Any],
    weights: list[float] | None = None,
) -> VotingRegressor:
    """Combine candidate predictions by uniform or development-CV-derived weights."""
    if len(fitted_candidate_pipelines) < 2:
        raise ValueError("Voting needs at least two base model pipelines.")
    estimators = [
        (name, deepcopy(pipeline))
        for name, pipeline in fitted_candidate_pipelines.items()
    ]
    if weights is not None and len(weights) != len(estimators):
        raise ValueError("There must be exactly one weight per ensemble member.")
    return VotingRegressor(estimators=estimators, weights=weights, n_jobs=1)


def build_stacking_regressor(
    fitted_candidate_pipelines: dict[str, Any],
    n_splits: int = 5,
) -> StackingRegressor:
    """Stack model predictions using internal shuffled CV on the development rows."""
    if len(fitted_candidate_pipelines) < 2:
        raise ValueError("Stacking needs at least two base model pipelines.")
    estimators = [
        (name, deepcopy(pipeline))
        for name, pipeline in fitted_candidate_pipelines.items()
    ]
    inner_cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=inner_cv,
        passthrough=False,
        n_jobs=1,
    )

