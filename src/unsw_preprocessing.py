
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT.parent / "data" / "unsw_nb15" / "raw"
OUTPUT_DIR = ROOT / "data" / "unsw_nb15" / "processed"

TRAIN_FILE = RAW_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = RAW_DIR / "UNSW_NB15_testing-set.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading UNSW-NB15 datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    # Remove identifier and target columns from input features.
    columns_to_drop = ["id", "label", "attack_cat"]

    X_train = train_df.drop(columns=columns_to_drop)
    X_test = test_df.drop(columns=columns_to_drop)

    # Binary classification: 0 = Normal, 1 = Attack.
    y_train = train_df["label"].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.float32)

    # Identify numerical and categorical features.
    categorical_columns = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_columns = [
        column for column in X_train.columns
        if column not in categorical_columns
    ]

    print("Numerical features:", len(numerical_columns))
    print("Categorical features:", categorical_columns)

    # Numerical preprocessing.
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical preprocessing.
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Apply the appropriate preprocessing to each column type.
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])

    print("Fitting preprocessing on training data...")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Convert to dense float32 arrays for PyTorch.
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(
        X_train_processed, dtype=np.float32
    )
    X_test_processed = np.asarray(
        X_test_processed, dtype=np.float32
    )

    # Save processed datasets.
    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        X=X_train_processed,
        y=y_train,
    )

    np.savez_compressed(
        OUTPUT_DIR / "test.npz",
        X=X_test_processed,
        y=y_test,
    )

    # Save the fitted preprocessing object for future use.
    joblib.dump(
        preprocessor,
        OUTPUT_DIR / "preprocessor.joblib",
    )

    # Save feature names.
    feature_names = preprocessor.get_feature_names_out()

    joblib.dump(
        feature_names,
        OUTPUT_DIR / "feature_names.joblib",
    )

    print("\nUNSW-NB15 preprocessing completed!")
    print("Training shape:", X_train_processed.shape)
    print("Testing shape:", X_test_processed.shape)
    print("Training labels:", np.bincount(y_train.astype(int)))
    print("Testing labels:", np.bincount(y_test.astype(int)))
    print("Number of input features:", X_train_processed.shape[1])
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
