
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(f"\n{model_name} Results")
    print("-" * 40)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Create confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["Low", "Average", "High"]
    )

    os.makedirs("results/figures", exist_ok=True)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Average", "High"],
        yticklabels=["Low", "Average", "High"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Performance")
    plt.ylabel("Actual Performance")

    plt.tight_layout()

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"results/figures/{filename}_confusion_matrix.png"
    )

    plt.close()

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }


def save_comparison(results):

    os.makedirs("results/metrics", exist_ok=True)

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        "results/metrics/classification_comparison.csv",
        index=False
    )

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    return comparison
