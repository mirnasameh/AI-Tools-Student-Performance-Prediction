
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


def train_linear_regression(
    preprocessor,
    X_train,
    y_train
):

    # Keep only the five strongest predictors; selected with 5-fold CV on
    # the training split to remove noise features from the linear fit.
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_regression, k=5)),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)

    print("Linear Regression training completed!")

    return model
