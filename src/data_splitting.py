"""Create one final holdout and development-only cross-validation folds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, train_test_split

from .config import (
    CV_FOLDS,
    GROUP_COLUMN,
    RANDOM_STATE,
    REPEATED_CV_REPEATS,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass
class DataSplit:
    """Keep features, labels, and optional groups aligned after the holdout split."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series | None
    groups_test: pd.Series | None


def create_holdout_split(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    target_column: str = TARGET_COLUMN,
    group_column: str = GROUP_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """Split rows once into development and final test portions.

    Deterministic feature columns are safe to create before this split. Any learned
    imputation, scaling, or encoding is fitted later inside each model pipeline.
    """
    if target_column in feature_columns:
        raise ValueError(f"{target_column!r} is the target and cannot be an input feature.")
    missing = sorted((set(feature_columns) | {target_column}) - set(dataframe.columns))
    if missing:
        raise ValueError(f"Cannot split data; missing columns: {missing}")

    X = dataframe.loc[:, feature_columns].copy()
    y = pd.to_numeric(dataframe[target_column], errors="coerce")
    if y.isna().any():
        raise ValueError("Target contains missing or non-numeric prices; clean it before splitting.")

    groups: pd.Series | None = None
    if group_column in dataframe.columns:
        groups = dataframe[group_column].fillna("__missing_group__").astype("string")
        X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
            X,
            y,
            groups,
            test_size=test_size,
            random_state=random_state,
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )
        groups_train = groups_test = None

    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        groups_train=None if groups_train is None else groups_train.reset_index(drop=True),
        groups_test=None if groups_test is None else groups_test.reset_index(drop=True),
    )


def create_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None = None,
    n_splits: int = CV_FOLDS,
    n_repeats: int = REPEATED_CV_REPEATS,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Materialize comparable CV splits using development data only."""
    splitters: dict[str, Any] = {
        "KFold": KFold(n_splits=n_splits, shuffle=True, random_state=random_state),
        "RepeatedKFold": RepeatedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
        ),
    }
    split_data: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        name: list(splitter.split(X, y)) for name, splitter in splitters.items()
    }

    if groups is not None:
        group_count = int(groups.nunique(dropna=False))
        group_folds = min(n_splits, group_count)
        if group_folds < 2:
            raise ValueError("GroupKFold needs at least two distinct groups.")
        group_splitter = GroupKFold(n_splits=group_folds)
        split_data["GroupKFold"] = list(group_splitter.split(X, y, groups))
    return split_data

