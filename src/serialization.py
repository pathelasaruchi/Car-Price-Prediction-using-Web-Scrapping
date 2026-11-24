"""Save a fitted pipeline and its reproducibility metadata."""

from __future__ import annotations

import json
import hashlib
from importlib.metadata import PackageNotFoundError, version
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import TARGET_COLUMN


def _package_version(distribution_name: str) -> str | None:
    """Return a dependency version, or None when an optional package is not installed."""
    try:
        return version(distribution_name)
    except PackageNotFoundError:
        return None


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/Pandas values into standard JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def save_model_bundle(
    fitted_model: Any,
    model_name: str,
    feature_columns: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    metrics: dict[str, Any],
    training_rows: int,
    source_path: Path,
    model_dir: Path,
) -> tuple[Path, Path]:
    """Persist the complete preprocessing/model pipeline and a JSON sidecar."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if not source_path.is_file():
        raise FileNotFoundError(f"Training data file does not exist: {source_path}")
    safe_model_name = model_name.lower().replace(" ", "_")
    model_path = model_dir / f"{safe_model_name}_pipeline.joblib"
    metadata_path = model_dir / f"{safe_model_name}_metadata.json"

    # The estimator is a full sklearn pipeline, so its fitted imputers/encoders/scaler
    # travel with the model and inference uses exactly the training transformations.
    joblib.dump(fitted_model, model_path)
    metadata = {
        "model_name": model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_data_path": str(source_path),
        "source_data_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "training_rows": int(training_rows),
        "feature_columns": list(feature_columns),
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "target_column": TARGET_COLUMN,
        "metrics": _json_safe(metrics),
        "python_version": platform.python_version(),
        "dependency_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": _package_version("xgboost"),
            "catboost": _package_version("catboost"),
            "optuna": _package_version("optuna"),
            "shap": _package_version("shap"),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return model_path, metadata_path

