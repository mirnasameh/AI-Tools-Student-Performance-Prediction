
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


def train_knn(
    preprocessor,
    X_train,
    y_train
):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="minkowski",
            p=2
        ))
    ])

    model.fit(X_train, y_train)

    print("KNN training completed!")

    return model
