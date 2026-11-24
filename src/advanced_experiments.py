"""Coordinate development-only tuning, selection, target, and ensemble experiments."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from .config import RANDOM_STATE, REPORTS_DIR, TUNING_CV_FOLDS
from .data_splitting import DataSplit
from .ensemble import (
    build_stacking_regressor,
    build_voting_regressor,
    inverse_rmse_weights,
)
from .evaluation import (
    compare_cv_strategies,
    evaluate_pipeline_cv,
    select_top_models,
)
from .feature_selection import build_feature_selection_candidates, compare_feature_selection
from .models import ModelSpec
from .preprocessing import build_model_pipeline
from .target_transformation import build_log_target_estimator, compare_target_scales
from .tuning import fit_with_early_stopping, optuna_search, randomized_search


def _fresh_pipeline(
    model_spec: ModelSpec,
    numeric_features: list[str],
    categorical_features: list[str],
) -> Any:
    """Create an unfitted preprocessing/model pipeline for a new experiment."""
    return build_model_pipeline(
        clone(model_spec.estimator),
        numeric_features,
        categorical_features,
        scale_numeric=model_spec.scale_numeric,
    )


def run_advanced_experiments(
    baseline_table: pd.DataFrame,
    model_specs: dict[str, ModelSpec],
    development: DataSplit,
    numeric_features: list[str],
    categorical_features: list[str],
    cv_splits: dict[str, list[tuple[Any, Any]]],
    randomized_iterations: int = 10,
    optuna_trials: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run expensive experiments using only the training/development rows."""
    X_train = development.X_train
    y_train = development.y_train
    shared_splits = cv_splits["KFold"]
    top_baselines = select_top_models(baseline_table, count=3)
    experiment_rows: list[dict[str, Any]] = []
    experiment_estimators: dict[str, Any] = {}

    metrics_dir = REPORTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Compare fold strategies for the leading baseline rather than multiplying the
    # more expensive Group/RepeatedKFold workload across every model.
    leading_name = str(top_baselines.iloc[0]["model"])
    split_comparison = compare_cv_strategies(
        leading_name,
        model_specs[leading_name],
        X_train,
        y_train,
        numeric_features,
        categorical_features,
        cv_splits,
    )
    split_comparison.to_csv(metrics_dir / "cv_strategy_comparison.csv", index=False)

    # Search on three shuffled development folds for reasonable runtime; rescore
    # final tuned candidates on the common five-fold development splits.
    tuning_fold_count = min(TUNING_CV_FOLDS, len(X_train))
    tuning_splitter = KFold(
        n_splits=tuning_fold_count,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    tuning_splits = list(tuning_splitter.split(X_train, y_train))
    randomized_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    early_stopping_rows: list[dict[str, Any]] = []

    for model_name in ("Random Forest", "XGBoost", "CatBoost"):
        # RandomizedSearchCV demonstrates sampling a fixed parameter distribution.
        _, random_summary = randomized_search(
            model_name,
            X_train,
            y_train,
            numeric_features,
            categorical_features,
            tuning_splits,
            n_iter=randomized_iterations,
        )
        randomized_rows.append(
            {
                "model": model_name,
                "best_cv_rmse": random_summary["best_cv_rmse"],
                "best_hyperparameters": json.dumps(random_summary["best_params"], default=str),
                "training_time_seconds": random_summary["training_time_seconds"],
            }
        )

        # Optuna is the main search; its best model is evaluated on the shared folds.
        optuna_study, optuna_summary = optuna_search(
            model_name,
            X_train,
            y_train,
            numeric_features,
            categorical_features,
            tuning_splits,
            n_trials=optuna_trials,
        )
        tuned_metrics = evaluate_pipeline_cv(
            model_name,
            optuna_summary["best_estimator"],
            X_train,
            y_train,
            shared_splits,
        )
        baseline_row = baseline_table.loc[baseline_table["model"] == model_name].iloc[0]
        tuning_rows.append(
            {
                "Model": model_name,
                "Baseline CV RMSE": float(baseline_row["cv_rmse"]),
                "Baseline CV MAE": float(baseline_row["cv_mae"]),
                "Baseline CV R2": float(baseline_row["cv_r2"]),
                "Tuned CV RMSE": tuned_metrics["cv_rmse"],
                "Tuned CV MAE": tuned_metrics["cv_mae"],
                "Tuned CV R2": tuned_metrics["cv_r2"],
                "Best hyperparameters": json.dumps(optuna_study.best_params, default=str),
                "Training time (seconds)": optuna_summary["training_time_seconds"],
            }
        )
        experiment_estimators[f"{model_name} (Optuna)"] = optuna_summary["best_estimator"]
        experiment_rows.append({**tuned_metrics, "model": f"{model_name} (Optuna)"})

        # XGBoost/CatBoost early stopping is inspected on one development fold.
        # The fold validation rows are never the final test rows.
        if model_name in {"XGBoost", "CatBoost"}:
            fold_train_indices, fold_validation_indices = shared_splits[0]
            early_stopped, best_iteration = fit_with_early_stopping(
                model_name,
                X_train.iloc[fold_train_indices],
                y_train.iloc[fold_train_indices],
                X_train.iloc[fold_validation_indices],
                y_train.iloc[fold_validation_indices],
                numeric_features,
                categorical_features,
                best_params=optuna_study.best_params,
            )
            validation_X = X_train.iloc[fold_validation_indices]
            validation_y = y_train.iloc[fold_validation_indices]
            validation_predictions = early_stopped.predict(validation_X)
            early_stopping_rows.append(
                {
                    "model": model_name,
                    "best_iteration": best_iteration,
                    "validation_mae": float(
                        mean_absolute_error(validation_y, validation_predictions)
                    ),
                    "validation_rmse": float(
                        mean_squared_error(validation_y, validation_predictions) ** 0.5
                    ),
                    "validation_r2": float(r2_score(validation_y, validation_predictions)),
                    "validation_mape_percent": float(
                        mean_absolute_percentage_error(validation_y, validation_predictions) * 100
                    ),
                    "note": "One development fold only; not a final performance estimate.",
                }
            )

    pd.DataFrame(randomized_rows).to_csv(
        metrics_dir / "randomized_search_demonstration.csv",
        index=False,
    )
    pd.DataFrame(tuning_rows).to_csv(
        metrics_dir / "hyperparameter_comparison.csv",
        index=False,
    )
    pd.DataFrame(early_stopping_rows).to_csv(
        metrics_dir / "early_stopping_fold_check.csv",
        index=False,
    )

    # Compare no selection, SelectKBest, and RFECV for the leading model family.
    feature_candidates = build_feature_selection_candidates(
        model_specs[leading_name],
        numeric_features,
        categorical_features,
    )
    feature_table = compare_feature_selection(
        feature_candidates,
        X_train,
        y_train,
        shared_splits,
    )
    feature_table.to_csv(metrics_dir / "feature_selection_comparison.csv", index=False)
    for name, candidate in feature_candidates.items():
        metrics = evaluate_pipeline_cv(name, candidate, X_train, y_train, shared_splits)
        experiment_rows.append(metrics)
        experiment_estimators[name] = candidate

    # The log-target wrapper inverse-transforms predictions, so CV errors remain INR.
    leading_pipeline = _fresh_pipeline(
        model_specs[leading_name],
        numeric_features,
        categorical_features,
    )
    target_scale_table = compare_target_scales(
        leading_pipeline,
        X_train,
        y_train,
        shared_splits,
    )
    target_scale_table.to_csv(metrics_dir / "target_scale_comparison.csv", index=False)
    log_target_pipeline = build_log_target_estimator(leading_pipeline)
    log_metrics = evaluate_pipeline_cv(
        f"{leading_name} (log1p target)",
        log_target_pipeline,
        X_train,
        y_train,
        shared_splits,
    )
    experiment_rows.append(log_metrics)
    experiment_estimators[log_metrics["model"]] = log_target_pipeline

    # Weighted voting uses inverse CV RMSE; stacking learns a meta-model from
    # out-of-fold predictions on development rows only.
    top_names = top_baselines["model"].astype(str).tolist()
    base_pipelines = {
        f"base_{index}": _fresh_pipeline(
            model_specs[name],
            numeric_features,
            categorical_features,
        )
        for index, name in enumerate(top_names, start=1)
    }
    weights = {
        f"base_{index}": float(
            baseline_table.loc[baseline_table["model"] == name, "cv_rmse"].iloc[0]
        )
        for index, name in enumerate(top_names, start=1)
    }
    voting = build_voting_regressor(
        base_pipelines,
        weights=inverse_rmse_weights(weights),
    )
    stacking = build_stacking_regressor(base_pipelines)
    for name, estimator in (("Weighted Voting", voting), ("Stacking", stacking)):
        metrics = evaluate_pipeline_cv(name, estimator, X_train, y_train, shared_splits)
        experiment_rows.append(metrics)
        experiment_estimators[name] = estimator

    return experiment_rows, experiment_estimators

