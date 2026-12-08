
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# Dataset location
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "cleaned_dataset.xlsx"
# Target column
TARGET_COLUMN = "final_score"


def load_data():
    df = pd.read_excel(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nDataset columns:")
    print(df.columns.tolist())

    return df


def prepare_data():

    df = load_data()

    # Check that the target exists
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found."
        )

    # Remove rows with missing target values
    df = df.dropna(subset=[TARGET_COLUMN]).copy()

    # Create classification target
    df["performance_level"] = pd.cut(
        df[TARGET_COLUMN],
        bins=[-float("inf"), 60, 80, float("inf")],
        labels=["Low", "Average", "High"],
        right=False
    )

    # Exclude target-related columns and identifiers
    excluded_columns = [
        "student_id",
        "final_score",
        "exam_score",
        "assignment_score",
        "performance_level",
        "passed",
        "performance_category"
    ]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    y = df["performance_level"]

    # Keep only columns with usable data
    X = X.dropna(axis=1, how="all")

    # Identify numerical and categorical features
    numerical_features = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ]
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nClass distribution:")
    print(y.value_counts())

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
    prepare_data()