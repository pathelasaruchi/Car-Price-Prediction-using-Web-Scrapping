"""Build fold-safe preprocessing and estimator pipelines."""

from __future__ import annotations

from typing import Any, Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Build numeric and categorical transformations without fitting them.

    The returned transformer is fitted only by the surrounding model pipeline on
    the current training fold. Tree models use the same imputation/encoding but skip
    scaling; Linear/Ridge models opt into StandardScaler.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, Any, Sequence[str]]] = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, list(numeric_features)))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, list(categorical_features)))
    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_pipeline(
    estimator: Any,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    scale_numeric: bool = False,
    selector: Any | None = None,
) -> Pipeline:
    """Connect preprocessing, an optional selector, and an estimator."""
    steps: list[tuple[str, Any]] = [
        (
            "preprocess",
            build_preprocessor(numeric_features, categorical_features, scale_numeric),
        )
    ]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", estimator))
    return Pipeline(steps=steps)

