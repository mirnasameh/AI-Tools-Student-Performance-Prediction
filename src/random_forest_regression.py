
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline


def train_random_forest_regression(
    preprocessor,
    X_train,
    y_train
):

    # Hyperparameters and the five-feature subset were tuned with 5-fold CV
    # on the training split for lower MAE.
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_regression, k=5)),
        ("regressor", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    print("Random Forest Regressor training completed!")

    return model
