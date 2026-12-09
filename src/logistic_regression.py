
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def train_logistic_regression(
    preprocessor,
    X_train,
    y_train
):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    print("Logistic Regression training completed!")

    return model
