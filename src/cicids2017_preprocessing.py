from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "cicids2017"
OUTPUT_DIR = DATA_DIR / "processed"

RANDOM_STATE = 42
MAX_BENIGN_PER_FILE = 50_000
TEST_SIZE = 0.20

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(DATA_DIR.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    sampled_frames = []

    print(f"Found {len(files)} Parquet files.")

    # --------------------------------------------------
    # 1. Load and sample each file
    # --------------------------------------------------

    for file_path in files:
        print(f"\nProcessing: {file_path.name}")

        df = pd.read_parquet(file_path)

        if "Label" not in df.columns:
            raise ValueError(
                f"'Label' column missing from {file_path.name}"
            )

        # Remove rows without labels.
        df = df.dropna(subset=["Label"]).copy()

        # Normalize labels for consistent processing.
        df["Label"] = (
            df["Label"]
            .astype(str)
            .str.strip()
        )

        # CIC-IDS2017 uses Benign for normal traffic.
        df["binary_label"] = (
            df["Label"].str.casefold() != "benign"
        ).astype(np.int8)

        # Keep all attack records.
        attacks = df[df["binary_label"] == 1]

        # Sample benign records to limit memory use.
        benign = df[df["binary_label"] == 0]

        if len(benign) > MAX_BENIGN_PER_FILE:
            benign = benign.sample(
                n=MAX_BENIGN_PER_FILE,
                random_state=RANDOM_STATE,
            )

        sampled = pd.concat(
            [benign, attacks],
            ignore_index=True,
        )

        sampled_frames.append(sampled)

        print(f"  Original rows: {len(df):,}")
        print(f"  Benign retained: {len(benign):,}")
        print(f"  Attack records retained: {len(attacks):,}")

        del df, benign, attacks, sampled

    # --------------------------------------------------
    # 2. Combine records
    # --------------------------------------------------

    data = pd.concat(
        sampled_frames,
        ignore_index=True,
    )

    del sampled_frames

    # Keep the original labels for reporting.
    original_labels = data["Label"].copy()

    y = data["binary_label"].to_numpy(dtype=np.int8)

    # Remove both target columns from the features.
    X = data.drop(
        columns=["Label", "binary_label"]
    )

    # --------------------------------------------------
    # 3. Validate and clean features
    # --------------------------------------------------

    # CIC-IDS2017 traffic features should be numeric.
    # Convert invalid feature values to NaN.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with NaN.
    X = X.replace([np.inf, -np.inf], np.nan)

    # Drop columns that contain no usable numeric values.
    X = X.dropna(axis=1, how="all")

    # Use training-set medians to fill missing values later.
    # Split before fitting any preprocessing transformations.
    X_train, X_test, y_train, y_test, labels_train, labels_test = (
        train_test_split(
            X,
            y,
            original_labels.to_numpy(),
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    # Drop features that have no variation in training data.
    varying_columns = X_train.columns[
        X_train.nunique(dropna=False) > 1
    ]

    X_train = X_train[varying_columns].copy()
    X_test = X_test[varying_columns].copy()

    # Learn imputation values from training data only.
    medians = X_train.median().fillna(0)

    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    # --------------------------------------------------
    # 4. Scale using training data only
    # --------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Float32 reduces storage and training memory use.
    X_train_scaled = X_train_scaled.astype(np.float32)
    X_test_scaled = X_test_scaled.astype(np.float32)

    # --------------------------------------------------
    # 5. Save processed datasets
    # --------------------------------------------------

    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        X=X_train_scaled,
        y=y_train,
    )

    np.savez_compressed(
        OUTPUT_DIR / "test.npz",
        X=X_test_scaled,
        y=y_test,
    )

    joblib.dump(
        {
            "scaler": scaler,
            "medians": medians,
            "feature_columns": list(varying_columns),
        },
        OUTPUT_DIR / "preprocessor.joblib",
    )

    # --------------------------------------------------
    # 6. Save a summary
    # --------------------------------------------------

    summary = {
        "dataset": "CIC-IDS2017",
        "sampling": {
            "method": "Keep all attack records and sample benign records",
            "maximum_benign_per_file": MAX_BENIGN_PER_FILE,
            "random_state": RANDOM_STATE,
        },
        "original_files": [p.name for p in files],
        "training_records": int(len(y_train)),
        "testing_records": int(len(y_test)),
        "feature_count": int(X_train_scaled.shape[1]),
        "training_label_distribution": {
            "benign": int(np.sum(y_train == 0)),
            "attack": int(np.sum(y_train == 1)),
        },
        "testing_label_distribution": {
            "benign": int(np.sum(y_test == 0)),
            "attack": int(np.sum(y_test == 1)),
        },
        "original_attack_labels": sorted(
            original_labels.unique().tolist()
        ),
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nPreprocessing completed successfully.")
    print(f"Training shape: {X_train_scaled.shape}")
    print(f"Testing shape:  {X_test_scaled.shape}")
    print(f"Output folder:  {OUTPUT_DIR}")
    print("\nTraining labels:", summary["training_label_distribution"])
    print("Testing labels:", summary["testing_label_distribution"])


if __name__ == "__main__":
    main()
