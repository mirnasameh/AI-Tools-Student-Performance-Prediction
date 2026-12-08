
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline


def train_random_forest_regression(
    preprocessor,
    X_train,
    y_train
):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    print("Random Forest Regressor training completed!")

    return model
