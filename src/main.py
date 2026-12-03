from data_preparation import prepare_data
from logistic_regression import train_logistic_regression
from knn import train_knn
from classification_evaluation import evaluate_model, save_comparison


def main():

    print("=" * 50)
    print("ACADEMIC PERFORMANCE CLASSIFICATION")
    print("=" * 50)

    # Step 1: Prepare data
    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    # Step 2: Train Logistic Regression
    print("\nTraining Logistic Regression...")

    logistic_model = train_logistic_regression(
        preprocessor, X_train, y_train
    )

    # Step 3: Train KNN
    print("\nTraining KNN...")

    knn_model = train_knn(
        preprocessor, X_train, y_train
    )

    # Step 4: Evaluate models
    results = []

    results.append(
        evaluate_model(
            logistic_model,
            X_test,
            y_test,
            "Logistic Regression"
        )
    )

    results.append(
        evaluate_model(
            knn_model,
            X_test,
            y_test,
            "KNN"
        )
    )

    # Step 5: Compare models
    save_comparison(results)

    print("\nClassification completed successfully!")


if __name__ == "__main__":
    main()
