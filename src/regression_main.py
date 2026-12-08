
from regression_data_preparation import prepare_regression_data

from linear_regression import train_linear_regression

from random_forest_regression import train_random_forest_regression

from regression_evaluation import (
    evaluate_regression_model,
    save_regression_comparison,
    save_regression_predictions
)


def main():

    print("=" * 50)
    print("ACADEMIC PERFORMANCE REGRESSION")
    print("=" * 50)

    # Step 1: Prepare data

    X_train, X_test, y_train, y_test, preprocessor = (
        prepare_regression_data()
    )

    # Step 2: Train Linear Regression

    print("\nTraining Linear Regression...")

    linear_model = train_linear_regression(
        preprocessor,
        X_train,
        y_train
    )

    # Step 3: Train Random Forest Regressor

    print("\nTraining Random Forest Regressor...")

    random_forest_model = train_random_forest_regression(
        preprocessor,
        X_train,
        y_train
    )

    # Step 4: Evaluate both models

    results = []

    predictions_by_model = {}

    linear_metrics, linear_predictions = (
        evaluate_regression_model(
            linear_model,
            X_test,
            y_test,
            "Linear Regression"
        )
    )

    results.append(linear_metrics)

    predictions_by_model["Linear_Regression_Prediction"] = (
        linear_predictions
    )

    random_forest_metrics, random_forest_predictions = (
        evaluate_regression_model(
            random_forest_model,
            X_test,
            y_test,
            "Random Forest Regressor"
        )
    )

    results.append(random_forest_metrics)

    predictions_by_model["Random_Forest_Prediction"] = (
        random_forest_predictions
    )

    # Step 5: Compare models

    save_regression_comparison(results)

    # Step 6: Save predictions

    save_regression_predictions(
        y_test,
        predictions_by_model
    )

    print("\nRegression completed successfully!")


if __name__ == "__main__":
    main()
