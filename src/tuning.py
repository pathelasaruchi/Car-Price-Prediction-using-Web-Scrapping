"""Demonstrate randomized search, Optuna, and fold-local early stopping."""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import randint, loguniform, uniform
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from .config import OPTUNA_TRIALS, RANDOM_STATE
from .models import create_model_spec
from .preprocessing import build_model_pipeline, build_preprocessor


def _search_space(model_name: str) -> dict[str, Any]:
    """Return defensible ranges for a randomized-search demonstration."""
    if model_name == "Random Forest":
        return {
            "model__n_estimators": randint(200, 901),
            "model__max_depth": [None, 8, 12, 16, 24],
            "model__min_samples_split": randint(2, 12),
            "model__min_samples_leaf": randint(1, 8),
            "model__max_features": ["sqrt", 0.5, 0.75, 1.0],
        }
    if model_name == "XGBoost":
        return {
            "model__n_estimators": randint(300, 1201),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(3, 11),
            "model__min_child_weight": loguniform(0.5, 12),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_alpha": loguniform(1e-8, 10),
            "model__reg_lambda": loguniform(0.1, 20),
        }
    if model_name == "CatBoost":
        return {
            "model__iterations": randint(300, 1201),
            "model__depth": randint(4, 11),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__l2_leaf_reg": loguniform(1, 30),
            "model__random_strength": loguniform(1e-3, 10),
        }
    raise ValueError(f"Randomized search is configured only for RF/XGBoost/CatBoost, not {model_name!r}.")


def randomized_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int = 20,
    random_state: int = RANDOM_STATE,
) -> tuple[RandomizedSearchCV, dict[str, Any]]:
    """Run the learning-oriented RandomizedSearchCV experiment on training data."""
    if n_iter < 1:
        raise ValueError("n_iter must be at least one.")
    spec = create_model_spec(model_name)
    pipeline = build_model_pipeline(
        deepcopy(spec.estimator),
        numeric_features,
        categorical_features,
        scale_numeric=spec.scale_numeric,
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=_search_space(model_name),
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=cv_splits,
        refit=True,
        random_state=random_state,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    started = perf_counter()
    search.fit(X_train, y_train)
    elapsed = perf_counter() - started
    summary = {
        "model": model_name,
        "search": "RandomizedSearchCV",
        "best_cv_rmse": float(-search.best_score_),
        "best_params": search.best_params_,
        "training_time_seconds": elapsed,
        "best_estimator": search.best_estimator_,
    }
    return search, summary


def _suggest_optuna_parameters(trial: Any, model_name: str) -> dict[str, Any]:
    """Suggest model-specific parameters; distributions reflect common useful ranges."""
    if model_name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 24]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.75, 1.0]),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 12, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        }
    if model_name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 1200, step=100),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10, log=True),
        }
    raise ValueError(f"Optuna search is configured only for RF/XGBoost/CatBoost, not {model_name!r}.")


def optuna_search(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_trials: int = OPTUNA_TRIALS,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, dict[str, Any]]:
    """Tune a model with Optuna while scoring only development folds."""
    try:
        import optuna
    except ImportError as error:
        raise ImportError("Install Optuna with `pip install optuna` to run this search.") from error

    if n_trials < 1:
        raise ValueError("n_trials must be at least one.")
    spec = create_model_spec(model_name)

    # Optuna's objective creates a fresh estimator and full preprocessing pipeline
    # for each trial; cross_validate then clones/refits it separately in every fold.
    def objective(trial: Any) -> float:
        parameters = _suggest_optuna_parameters(trial, model_name)
        estimator = clone(spec.estimator).set_params(**parameters)
        pipeline = build_model_pipeline(
            estimator,
            numeric_features,
            categorical_features,
            scale_numeric=spec.scale_numeric,
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_splits,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        return float(-np.mean(scores["test_score"]))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    started = perf_counter()
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    elapsed = perf_counter() - started

    # Refit the winning configuration on all development rows; final test rows remain unseen.
    best_estimator = clone(spec.estimator).set_params(**study.best_params)
    best_pipeline = build_model_pipeline(
        best_estimator,
        numeric_features,
        categorical_features,
        scale_numeric=spec.scale_numeric,
    )
    best_pipeline.fit(X_train, y_train)
    summary = {
        "model": model_name,
        "search": "Optuna",
        "best_cv_rmse": float(study.best_value),
        "best_params": study.best_params,
        "training_time_seconds": elapsed,
        "best_estimator": best_pipeline,
    }
    return study, summary


def fit_with_early_stopping(
    model_name: str,
    X_fold_train: pd.DataFrame,
    y_fold_train: pd.Series,
    X_fold_validation: pd.DataFrame,
    y_fold_validation: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    best_params: dict[str, Any] | None = None,
    patience: int = 50,
) -> tuple[Pipeline, int | None]:
    """Fit XGBoost/CatBoost with a validation fold drawn only from development data.

    Call this with one CV fold's training and validation rows. Do not pass the final
    test set as `X_fold_validation`; early stopping uses validation scores to choose
    the number of boosting rounds.
    """
    if model_name not in {"XGBoost", "CatBoost"}:
        raise ValueError("Early stopping is supported here for XGBoost or CatBoost only.")
    if patience < 1:
        raise ValueError("patience must be at least one.")

    estimator = clone(create_model_spec(model_name).estimator)
    parameters = dict(best_params or {})
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        scale_numeric=False,
    )

    # Fit preprocessing on the fold's training rows only, then apply those same
    # fitted transformations to that fold's validation rows.
    X_train_transformed = preprocessor.fit_transform(X_fold_train, y_fold_train)
    X_validation_transformed = preprocessor.transform(X_fold_validation)

    if model_name == "XGBoost":
        estimator.set_params(**parameters, early_stopping_rounds=patience)
        estimator.fit(
            X_train_transformed,
            y_fold_train,
            eval_set=[(X_validation_transformed, y_fold_validation)],
            verbose=False,
        )
    else:
        estimator.set_params(**parameters)
        estimator.fit(
            X_train_transformed,
            y_fold_train,
            eval_set=(X_validation_transformed, y_fold_validation),
            early_stopping_rounds=patience,
            verbose=False,
        )

    # Assemble the already-fitted components into a normal prediction pipeline.
    fitted_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
    best_iteration = getattr(estimator, "best_iteration", None)
    if best_iteration is None and hasattr(estimator, "get_best_iteration"):
        best_iteration = estimator.get_best_iteration()
    return fitted_pipeline, None if best_iteration is None else int(best_iteration)

