"""Factories for the requested baseline regression estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor

from .config import RANDOM_STATE


@dataclass(frozen=True)
class ModelSpec:
    """Pair an estimator with whether its numeric inputs should be scaled."""

    estimator: Any
    scale_numeric: bool = False


def create_model_spec(model_name: str) -> ModelSpec:
    """Create one named model so optional packages are required only when needed."""
    core_models: dict[str, ModelSpec] = {
        "Linear Regression": ModelSpec(LinearRegression(), scale_numeric=True),
        "Ridge Regression": ModelSpec(Ridge(alpha=1.0), scale_numeric=True),
        "Decision Tree": ModelSpec(DecisionTreeRegressor(random_state=RANDOM_STATE)),
        "Random Forest": ModelSpec(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
        "Gradient Boosting": ModelSpec(
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=RANDOM_STATE,
            )
        ),
    }
    if model_name in core_models:
        return core_models[model_name]

    if model_name == "XGBoost":
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise ImportError("Install XGBoost with `pip install xgboost` to run its baseline.") from error
        return ModelSpec(
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                n_jobs=1,
                tree_method="hist",
            )
        )

    if model_name == "CatBoost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as error:
            raise ImportError("Install CatBoost with `pip install catboost` to run its baseline.") from error
        return ModelSpec(
            CatBoostRegressor(
                iterations=400,
                learning_rate=0.05,
                depth=6,
                loss_function="RMSE",
                random_seed=RANDOM_STATE,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
        )
    raise ValueError(f"Unknown model name: {model_name!r}")


def create_baseline_models(require_optional_models: bool = True) -> dict[str, ModelSpec]:
    """Create the requested baseline set; optionally restrict to built-in sklearn models."""
    names = [
        "Linear Regression",
        "Ridge Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    ]
    if require_optional_models:
        names.extend(["XGBoost", "CatBoost"])
    return {name: create_model_spec(name) for name in names}

