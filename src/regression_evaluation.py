
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def evaluate_regression_model(
    model,
    X_test,
    y_test,
    model_name
):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    print(f"\n{model_name} Results")
    print("-" * 40)

    print("MAE:", mae)
    print("MSE:", mse)

    # Actual vs Predicted graph
    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))

    plt.scatter(y_test, predictions, alpha=0.6)

    lower = min(y_test.min(), predictions.min())
    upper = max(y_test.max(), predictions.max())

    plt.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--"
    )

    plt.title(f"{model_name} - Actual vs Predicted")
    plt.xlabel("Actual Final Score")
    plt.ylabel("Predicted Final Score")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        figures_dir / f"{filename}_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse
    }, predictions


def save_regression_comparison(results):

    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        metrics_dir / "regression_comparison.csv",
        index=False
    )

    print("\nRegression Model Comparison")
    print("=" * 50)

    print(comparison.to_string(index=False))

    best_model = comparison.loc[
        comparison["MAE"].idxmin(), "Model"
    ]

    print("\nBest model based on MAE:", best_model)

    return comparison


def save_regression_predictions(
    y_test,
    predictions_by_model
):

    predictions_dir = RESULTS_DIR / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame(
        {
            "Actual_Final_Score": y_test,
            **predictions_by_model
        },
        index=y_test.index
    )

    predictions_df.to_csv(
        predictions_dir / "regression_predictions.csv",
        index=False
    )

    print("\nPredictions saved successfully!")
