
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "cleaned_dataset.xlsx"

TARGET_COLUMN = "final_score"


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_excel(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nDataset columns:")
    print(df.columns.tolist())

    return df


def prepare_regression_data():

    df = load_data()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found."
        )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN], errors="coerce"
    )

    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    # Exclude identifiers and target-related columns.
    excluded_columns = [
    "student_id",
    "final_score",
    "passed",
    "performance_category"
]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    y = df[TARGET_COLUMN]

    X = X.dropna(axis=1, how="all")

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nRegression data preparation completed!")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nNumerical features:", numerical_features)
    print("\nCategorical features:", categorical_features)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )


if __name__ == "__main__":
    prepare_regression_data()
