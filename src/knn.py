
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


def train_knn(
    preprocessor,
    X_train,
    y_train
):

    # KNN is sensitive to irrelevant dimensions, so keep the three most
    # informative features. The neighbour count and uniform weighting were
    # selected with 5-fold CV on the training split (weighted F1).
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_classif, k=3)),
        ("classifier", KNeighborsClassifier(
            n_neighbors=25,
            weights="uniform",
            metric="minkowski",
            p=2
        ))
    ])

    model.fit(X_train, y_train)

    print("KNN training completed!")

    return model
