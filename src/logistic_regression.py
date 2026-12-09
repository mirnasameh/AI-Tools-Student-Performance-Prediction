
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def train_logistic_regression(
    preprocessor,
    X_train,
    y_train
):

    # Six-feature selection, regularisation strength and the removal of
    # class weighting were chosen with 5-fold CV on the training split.
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_classif, k=6)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            C=3.0,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    print("Logistic Regression training completed!")

    return model
