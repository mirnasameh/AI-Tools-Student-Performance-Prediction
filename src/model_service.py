"""UI-facing model service.

The service reuses the project's data-preparation and training functions as
they are. It only adds Streamlit caching and computes the same standard metrics
in memory so the pages can display them without writing files.
"""

from __future__ import annotations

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

CLASS_LABELS = ["Low", "Average", "High"]
CLASSIFICATION_MODELS = ["Logistic Regression", "KNN"]
REGRESSION_MODELS = ["Linear Regression", "Random Forest"]


@st.cache_resource(show_spinner=False)
def get_classification_bundle() -> dict:
    """Train and evaluate the two classification models once per process."""
    from data_preparation import prepare_data
    from knn import train_knn
    from logistic_regression import train_logistic_regression

    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    models = {
        "Logistic Regression": train_logistic_regression(
            preprocessor, X_train, y_train
        ),
        "KNN": train_knn(preprocessor, X_train, y_train),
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


@st.cache_resource(show_spinner=False)
def get_regression_bundle() -> dict:
    """Train and evaluate the two regression models once per process."""
    from linear_regression import train_linear_regression
    from random_forest_regression import train_random_forest_regression
    from regression_data_preparation import prepare_regression_data

    X_train, X_test, y_train, y_test, preprocessor = prepare_regression_data()

    models = {
        "Linear Regression": train_linear_regression(
            preprocessor, X_train, y_train
        ),
        "Random Forest": train_random_forest_regression(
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
