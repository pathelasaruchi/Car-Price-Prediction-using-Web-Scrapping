"""Generate SHAP explanations for a fitted tree-based preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def explain_tree_pipeline(
    fitted_pipeline: Any,
    X_background: pd.DataFrame,
    X_examples: pd.DataFrame,
    background_size: int = 100,
    explanation_size: int = 100,
) -> tuple[Any, Any, pd.DataFrame]:
    """Return SHAP values, their SHAP Explanation object, and the transformed inputs."""
    try:
        import shap
    except ImportError as error:
        raise ImportError("Install SHAP with `pip install shap` to create explanations.") from error

    if "preprocess" not in fitted_pipeline.named_steps or "model" not in fitted_pipeline.named_steps:
        raise ValueError("SHAP expects a fitted preprocessing pipeline with a 'model' step.")
    if background_size < 1 or explanation_size < 1:
        raise ValueError("SHAP sample sizes must be positive.")

    preprocessor = fitted_pipeline.named_steps["preprocess"]
    estimator = fitted_pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        raise ValueError("Choose a fitted tree-based estimator for TreeExplainer.")

    # Background rows approximate the reference population and control computation.
    background = X_background.sample(
        n=min(background_size, len(X_background)),
        random_state=42,
    )
    examples = X_examples.sample(
        n=min(explanation_size, len(X_examples)),
        random_state=42,
    )
    background_matrix = preprocessor.transform(background)
    example_matrix = preprocessor.transform(examples)
    feature_names = preprocessor.get_feature_names_out()

    # A fitted selector changes the transformed column set; align names to values.
    selector = fitted_pipeline.named_steps.get("select")
    if selector is not None and hasattr(selector, "get_support"):
        feature_names = feature_names[selector.get_support()]
        background_matrix = selector.transform(background_matrix)
        example_matrix = selector.transform(example_matrix)

    transformed_examples = pd.DataFrame(example_matrix, columns=feature_names, index=examples.index)
    explainer = shap.TreeExplainer(estimator, data=background_matrix)
    shap_explanation = explainer(transformed_examples)
    return explainer, shap_explanation, transformed_examples


def plot_global_shap(
    shap_explanation: Any,
    output_dir: Path | None = None,
    show: bool = True,
) -> list[Path]:
    """Create SHAP summary/bar plots, optionally displaying or saving them."""
    try:
        import shap
    except ImportError as error:
        raise ImportError("Install SHAP with `pip install shap` to create plots.") from error

    import matplotlib.pyplot as plt

    saved_paths: list[Path] = []
    plot_specs = (
        ("shap_summary.png", shap.plots.beeswarm),
        ("shap_global_importance.png", shap.plots.bar),
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for filename, plot_function in plot_specs:
        axis = plot_function(shap_explanation, show=False)
        figure = axis.figure
        figure.tight_layout()
        if output_dir is not None:
            output_path = output_dir / filename
            figure.savefig(output_path, dpi=160, bbox_inches="tight")
            saved_paths.append(output_path)
        if show:
            plt.show()
        plt.close(figure)
    return saved_paths


def explain_one_prediction(shap_explanation: Any, row_index: int = 0) -> pd.DataFrame:
    """Rank feature contributions for one car as increasing/decreasing its prediction."""
    if row_index < 0 or row_index >= len(shap_explanation.values):
        raise IndexError("row_index is outside the available SHAP explanation rows.")

    contributions = np.asarray(shap_explanation.values[row_index], dtype=float)
    names = list(shap_explanation.feature_names)
    explanation = pd.DataFrame(
        {
            "feature": names,
            "shap_value": contributions,
            "effect": np.where(contributions >= 0, "increased prediction", "decreased prediction"),
        }
    )
    return (
        explanation.assign(absolute_impact=explanation["shap_value"].abs())
        .sort_values("absolute_impact", ascending=False)
        .drop(columns="absolute_impact")
        .reset_index(drop=True)
    )

