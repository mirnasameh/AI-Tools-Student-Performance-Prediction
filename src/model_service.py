"""UI-facing model service.

The service reuses the project's data-preparation and training functions as
they are. It only adds Streamlit caching and computes the same standard metrics
in memory so the pages can display them without writing files.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

CLASS_LABELS = ["Low", "Medium", "High"]
CLASSIFICATION_MODELS = ["Logistic Regression", "KNN"]
REGRESSION_MODELS = ["Linear Regression", "Random Forest"]

_SRC_DIR = Path(__file__).resolve().parent
_DATA_PATH = _SRC_DIR.parent / "data" / "cleaned_dataset.xlsx"


def _files_signature(filenames: list[str]) -> tuple:
    """Return mtime-based cache signature so model caches invalidate on code/data edits."""
    paths = [_SRC_DIR / name for name in filenames] + [_DATA_PATH]
    return tuple(
        (str(path), path.stat().st_mtime_ns if path.exists() else 0)
        for path in paths
    )


@st.cache_resource(show_spinner=False)
def _cached_classification_bundle(cache_key: tuple) -> dict:
    """Train and evaluate the two classification models for a given code/data signature."""
    import data_preparation
    import knn
    import logistic_regression

    importlib.reload(data_preparation)
    importlib.reload(knn)
    importlib.reload(logistic_regression)

    X_train, X_test, y_train, y_test, preprocessor = data_preparation.prepare_data()

    models = {
        "Logistic Regression": logistic_regression.train_logistic_regression(
            preprocessor, X_train, y_train
        ),
        "KNN": knn.train_knn(preprocessor, X_train, y_train),
    }

    metrics: dict[str, dict] = {}
    for name, model in models.items():
        predictions = model.predict(X_test)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(
                precision_score(
                    y_test, predictions, average="weighted", zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test, predictions, average="weighted", zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_test, predictions, average="weighted", zero_division=0
                )
            ),
            "predictions": predictions,
        }

    return {
        "models": models,
        "metrics": metrics,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def get_classification_bundle() -> dict:
    """Return trained classification models, automatically retraining if source/data changed."""
    cache_key = (
        tuple(CLASS_LABELS),
        _files_signature(["data_preparation.py", "knn.py", "logistic_regression.py"]),
    )
    return _cached_classification_bundle(cache_key)


@st.cache_resource(show_spinner=False)
def _cached_regression_bundle(cache_key: tuple) -> dict:
    """Train and evaluate the two regression models for a given code/data signature."""
    import linear_regression
    import random_forest_regression
    import regression_data_preparation

    importlib.reload(regression_data_preparation)
    importlib.reload(linear_regression)
    importlib.reload(random_forest_regression)

    X_train, X_test, y_train, y_test, preprocessor = (
        regression_data_preparation.prepare_regression_data()
    )

    models = {
        "Linear Regression": linear_regression.train_linear_regression(
            preprocessor, X_train, y_train
        ),
        "Random Forest": random_forest_regression.train_random_forest_regression(
            preprocessor, X_train, y_train
        ),
    }

    metrics: dict[str, dict] = {}
    for name, model in models.items():
        predictions = model.predict(X_test)
        metrics[name] = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "mse": float(mean_squared_error(y_test, predictions)),
            "predictions": predictions,
        }

    return {
        "models": models,
        "metrics": metrics,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }


def get_regression_bundle() -> dict:
    """Return trained regression models, automatically retraining if source/data changed."""
    cache_key = _files_signature(
        [
            "regression_data_preparation.py",
            "linear_regression.py",
            "random_forest_regression.py",
        ]
    )
    return _cached_regression_bundle(cache_key)


def regression_defaults(X_train: pd.DataFrame) -> dict:
    """Build sensible per-field defaults from the training split."""
    defaults: dict = {}
    for column in X_train.columns:
        series = X_train[column]
        if pd.api.types.is_numeric_dtype(series):
            defaults[column] = float(series.median())
        else:
            mode = series.dropna().mode()
            defaults[column] = mode.iloc[0] if not mode.empty else "Unknown"
    return defaults


def build_regression_row(
    X_train: pd.DataFrame, overrides: dict
) -> pd.DataFrame:
    """Create a one-row frame for prediction, filling any missing field."""
    row = regression_defaults(X_train)
    row.update(overrides)
    frame = pd.DataFrame([row])[list(X_train.columns)]

    for column in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[column]):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            frame[column] = frame[column].astype("string").fillna("Unknown")

    return frame


def build_classification_row(
    X_train: pd.DataFrame, overrides: dict
) -> pd.DataFrame:
    """Create a one-row frame for classification prediction."""
    return build_regression_row(X_train, overrides)
