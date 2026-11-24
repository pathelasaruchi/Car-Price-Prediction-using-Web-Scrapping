"""Run the modular used-car price workflow from raw CSV through evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone

from .config import (
    MODELS_DIR,
    OPTUNA_TRIALS,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
)
from .data_cleaning import validate_and_clean_data
from .data_splitting import create_cv_splits, create_holdout_split
from .error_analysis import create_prediction_error_table, summarize_errors_by_segment
from .evaluation import (
    evaluate_baselines,
    evaluate_holdout,
)
from .feature_engineering import engineer_features, get_model_feature_columns
from .feature_selection import tree_feature_importance
from .models import ModelSpec, create_baseline_models
from .preprocessing import build_model_pipeline
from .serialization import save_model_bundle


def _write_json(path: Path, contents: dict[str, Any]) -> None:
    """Write a small human-readable report after making its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents, indent=2, default=str, allow_nan=False) + "\n")


def _pipeline_for_spec(
    spec: ModelSpec,
    numeric_features: list[str],
    categorical_features: list[str],
) -> Any:
    """Construct a fresh pipeline so each final fit starts from an unfitted estimator."""
    return build_model_pipeline(
        clone(spec.estimator),
        numeric_features,
        categorical_features,
        scale_numeric=spec.scale_numeric,
    )


def run_training(
    data_path: Path = RAW_DATA_PATH,
    run_advanced: bool = False,
    randomized_iterations: int = 10,
    optuna_trials: int = OPTUNA_TRIALS,
    generate_shap: bool = False,
) -> pd.DataFrame:
    """Run the baseline workflow and optionally launch advanced experiments."""
    # Create output folders on demand; the source CSV and scraper stay untouched.
    metrics_dir = REPORTS_DIR / "metrics"
    figures_dir = REPORTS_DIR / "figures"
    for directory in (PROCESSED_DATA_DIR, metrics_dir, figures_dir, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    # Load, audit, and preserve the original source file exactly as supplied.
    source_dataframe = pd.read_csv(data_path)
    cleaned_dataframe, audit = validate_and_clean_data(source_dataframe)
    _write_json(metrics_dir / "data_quality_audit.json", audit)

    # Deterministic feature engineering happens before splitting; no learned
    # preprocessing occurs here, so no information is learned from the test rows.
    featured_dataframe = engineer_features(cleaned_dataframe)
    processed_path = PROCESSED_DATA_DIR / "cars_features.csv"
    featured_dataframe.to_csv(processed_path, index=False)
    feature_columns, categorical_features, numeric_features = get_model_feature_columns(
        featured_dataframe
    )

    # Make the final holdout once. All cross-validation, tuning, and feature selection
    # below use only the training portion returned here.
    split = create_holdout_split(featured_dataframe, feature_columns)
    all_cv_splits = create_cv_splits(
        split.X_train,
        split.y_train,
        groups=split.groups_train,
    )
    kfold_splits = all_cv_splits["KFold"]

    # Compare the full set of requested fixed baselines using the same shuffled folds.
    model_specs = create_baseline_models(require_optional_models=True)
    baseline_table = evaluate_baselines(
        model_specs,
        split.X_train,
        split.y_train,
        numeric_features,
        categorical_features,
        kfold_splits,
    )
    baseline_table.to_csv(metrics_dir / "baseline_cv_comparison.csv", index=False)
    top_three = baseline_table.head(3).copy()
    top_three.to_csv(metrics_dir / "top3_models.csv", index=False)

    # Store every development-tested candidate and its CV results before final testing.
    candidate_estimators: dict[str, Any] = {
        name: _pipeline_for_spec(spec, numeric_features, categorical_features)
        for name, spec in model_specs.items()
    }
    candidate_cv_rows: list[dict[str, Any]] = baseline_table.to_dict(orient="records")
    if run_advanced:
        from .advanced_experiments import run_advanced_experiments

        advanced_rows, advanced_estimators = run_advanced_experiments(
            baseline_table,
            model_specs,
            split,
            numeric_features,
            categorical_features,
            all_cv_splits,
            randomized_iterations,
            optuna_trials,
        )
        candidate_estimators.update(advanced_estimators)
        candidate_cv_rows.extend(advanced_rows)

    candidate_cv_table = (
        pd.DataFrame(candidate_cv_rows)
        .drop_duplicates(subset=["model"], keep="last")
        .sort_values(["cv_rmse", "cv_mae"])
        .reset_index(drop=True)
    )
    candidate_cv_table.to_csv(metrics_dir / "development_cv_comparison.csv", index=False)

    # Select by development CV RMSE, with MAE as the tie-breaker; do not use final
    # test metrics to change hyperparameters or rerun development selection.
    selected_name = str(candidate_cv_table.iloc[0]["model"])
    if selected_name not in candidate_estimators:
        raise RuntimeError(f"No estimator was retained for selected model {selected_name!r}.")

    # Evaluate fixed candidate configurations on the final holdout only after all
    # development experiments have completed. This table is a final diagnostic.
    final_rows: list[dict[str, Any]] = []
    fitted_candidates: dict[str, Any] = {}
    predictions_by_candidate: dict[str, Any] = {}
    cv_lookup = candidate_cv_table.set_index("model")
    for candidate_name, estimator in candidate_estimators.items():
        fitted, holdout_metrics = evaluate_holdout(
            estimator,
            split.X_train,
            split.y_train,
            split.X_test,
            split.y_test,
        )
        fitted_candidates[candidate_name] = fitted
        predictions_by_candidate[candidate_name] = fitted.predict(split.X_test)
        cv_values = cv_lookup.loc[candidate_name].to_dict()
        final_rows.append(
            {
                "Model": candidate_name,
                "CV RMSE": cv_values.get("cv_rmse"),
                "CV MAE": cv_values.get("cv_mae"),
                "CV R2": cv_values.get("cv_r2"),
                "Test RMSE": holdout_metrics["test_rmse"],
                "Test MAE": holdout_metrics["test_mae"],
                "Test R2": holdout_metrics["test_r2"],
                "Training time (seconds)": holdout_metrics["training_time_seconds"],
                "Inference time (seconds/row)": holdout_metrics[
                    "inference_time_seconds_per_row"
                ],
            }
        )
    final_table = pd.DataFrame(final_rows).sort_values(["CV RMSE", "CV MAE"])
    final_table.to_csv(metrics_dir / "final_model_comparison.csv", index=False)

    # Persist the CV-selected model and keep its final test result as a reported
    # generalization check. Do not make post-test tuning changes in this run.
    selected_model = fitted_candidates[selected_name]
    selected_metrics = final_table.loc[final_table["Model"] == selected_name].iloc[0].to_dict()
    prediction_table = create_prediction_error_table(
        split.X_test,
        split.y_test,
        predictions_by_candidate[selected_name],
    )
    prediction_table.to_csv(metrics_dir / "selected_model_errors.csv", index=False)
    for segment_name, segment_table in summarize_errors_by_segment(prediction_table).items():
        segment_table.to_csv(metrics_dir / f"errors_by_{segment_name}.csv", index=False)

    # Tree feature importance is recorded when the selected estimator supports it.
    selected_steps = getattr(selected_model, "named_steps", {})
    selected_tree = selected_steps.get("model")
    if selected_tree is not None and hasattr(selected_tree, "feature_importances_"):
        tree_feature_importance(selected_model).to_csv(
            metrics_dir / "selected_model_feature_importance.csv",
            index=False,
        )

    # SHAP is optional and intentionally runs only when explicitly requested.
    if generate_shap:
        from .explainability import explain_tree_pipeline, plot_global_shap, explain_one_prediction

        if "preprocess" not in selected_steps or selected_tree is None:
            raise ValueError(
                "--shap requires the CV-selected model to be a tree-based preprocessing pipeline."
            )
        _, explanation, _ = explain_tree_pipeline(
            selected_model,
            split.X_train,
            split.X_test,
        )
        plot_global_shap(explanation, output_dir=figures_dir, show=False)
        explain_one_prediction(explanation).to_csv(
            metrics_dir / "individual_shap_explanation.csv",
            index=False,
        )

    model_path, metadata_path = save_model_bundle(
        selected_model,
        selected_name,
        feature_columns,
        numeric_features,
        categorical_features,
        selected_metrics,
        len(split.X_train),
        data_path,
        MODELS_DIR,
    )
    print(f"Source rows: {len(source_dataframe):,}; cleaned rows: {len(cleaned_dataframe):,}")
    print(f"Selected from development CV: {selected_name}")
    print(f"Saved final comparison: {metrics_dir / 'final_model_comparison.csv'}")
    print(f"Saved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")
    return final_table.reset_index(drop=True)


def main() -> None:
    """Parse command-line options and start the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH, help="Path to the finalized CSV.")
    parser.add_argument(
        "--advanced",
        action="store_true",
        help="Also run tuning, feature selection, target transforms, and ensembles (can be slow).",
    )
    parser.add_argument(
        "--randomized-iterations",
        type=int,
        default=10,
        help="RandomizedSearchCV samples per model when --advanced is enabled.",
    )
    parser.add_argument(
        "--optuna-trials",
        type=int,
        default=OPTUNA_TRIALS,
        help="Optuna trials per tuned model when --advanced is enabled.",
    )
    parser.add_argument(
        "--shap",
        action="store_true",
        help="Create SHAP plots for the selected tree model after fitting.",
    )
    args = parser.parse_args()
    run_training(
        data_path=args.data,
        run_advanced=args.advanced,
        randomized_iterations=args.randomized_iterations,
        optuna_trials=args.optuna_trials,
        generate_shap=args.shap,
    )


if __name__ == "__main__":
    main()

