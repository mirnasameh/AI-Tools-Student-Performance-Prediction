
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


def train_linear_regression(
    preprocessor,
    X_train,
    y_train
):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    print("Linear Regression training completed!")

    return model
