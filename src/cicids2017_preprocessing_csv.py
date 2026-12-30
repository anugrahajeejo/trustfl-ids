
from pathlib import Path
import json
import gc

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT / "data" / "cicids2017" / "interim"
    / "cicids2017_sampled_v1.csv"
)

OUTPUT_DIR = ROOT / "data" / "cicids2017" / "processed"

CHUNK_SIZE = 10_000
TEST_SIZE = 0.20
RANDOM_STATE = 42

CONSTANT_COLUMNS = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

DUPLICATE_COLUMNS = [
    "Fwd Header Length.1",
]


def main():

    # --------------------------------------------------
    # 1. Validate paths
    # --------------------------------------------------

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True)

    print("\nSTEP 1: Reading column information...")

    columns = pd.read_csv(INPUT_CSV, nrows=0).columns
    columns = columns.str.strip().tolist()

    if "Label" not in columns:
        raise ValueError("Label column missing.")

    removed = CONSTANT_COLUMNS + DUPLICATE_COLUMNS

    feature_columns = [
        c for c in columns
        if c != "Label" and c not in removed
    ]

    print("Original features:", len(columns) - 1)
    print("Features selected:", len(feature_columns))

    # --------------------------------------------------
    # 2. Read labels in chunks
    # --------------------------------------------------

    print("\nSTEP 2: Reading labels...")

    label_parts = []

    for chunk in pd.read_csv(
        INPUT_CSV,
        usecols=["Label"],
        chunksize=CHUNK_SIZE,
    ):

        labels = chunk["Label"].astype("string").str.strip()

        if labels.isna().any():
            raise ValueError("Missing labels found.")

        binary = (
            labels.str.casefold() != "benign"
        ).to_numpy(dtype=np.int8)

        label_parts.append(binary)

    y = np.concatenate(label_parts)

    del label_parts
    gc.collect()

    total_rows = len(y)

    print("Total records:", total_rows)
    print("Benign:", int(np.sum(y == 0)))
    print("Attacks:", int(np.sum(y == 1)))

    # --------------------------------------------------
    # 3. Create stratified split
    # --------------------------------------------------

    print("\nSTEP 3: Creating stratified split...")

    all_indices = np.arange(total_rows)

    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    y_train = y[train_indices].copy()
    y_test = y[test_indices].copy()

    train_count = len(train_indices)
    test_count = len(test_indices)

    # Maps original row positions to output positions.
    train_lookup = np.full(total_rows, -1, dtype=np.int32)
    test_lookup = np.full(total_rows, -1, dtype=np.int32)

    train_lookup[train_indices] = np.arange(
        train_count, dtype=np.int32
    )

    test_lookup[test_indices] = np.arange(
        test_count, dtype=np.int32
    )

    del all_indices, train_indices, test_indices, y
    gc.collect()

    # --------------------------------------------------
    # 4. Create disk-backed feature arrays
    # --------------------------------------------------

    print("\nSTEP 4: Creating disk-backed arrays...")

    feature_count = len(feature_columns)

    train_path = OUTPUT_DIR / "train_temp.dat"
    test_path = OUTPUT_DIR / "test_temp.dat"

    X_train = np.memmap(
        train_path,
        dtype=np.float32,
        mode="w+",
        shape=(train_count, feature_count),
    )

    X_test = np.memmap(
        test_path,
        dtype=np.float32,
        mode="w+",
        shape=(test_count, feature_count),
    )

    # --------------------------------------------------
    # 5. Read features and distribute into split arrays
    # --------------------------------------------------

    print("\nSTEP 5: Processing CSV chunks...")

    row_offset = 0

    for chunk in pd.read_csv(
        INPUT_CSV,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):

        chunk.columns = chunk.columns.str.strip()

        features = chunk[feature_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        features.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True,
        )

        values = features.to_numpy(
            dtype=np.float32,
            na_value=np.nan,
        )

        end = row_offset + len(chunk)

        train_positions = train_lookup[row_offset:end]
        test_positions = test_lookup[row_offset:end]

        train_mask = train_positions >= 0
        test_mask = test_positions >= 0

        if train_mask.any():
            X_train[train_positions[train_mask]] = (
                values[train_mask]
            )

        if test_mask.any():
            X_test[test_positions[test_mask]] = (
                values[test_mask]
            )

        row_offset = end

        print(f"Processed {row_offset:,}/{total_rows:,}")

        del chunk, features, values
        gc.collect()

    if row_offset != total_rows:
        raise RuntimeError("Unexpected source row count.")

    X_train.flush()
    X_test.flush()

    del train_lookup, test_lookup
    gc.collect()

    # --------------------------------------------------
    # 6. Calculate training medians
    # --------------------------------------------------

    print("\nSTEP 6: Calculating training medians...")

    medians = np.zeros(feature_count, dtype=np.float32)

    for j in range(feature_count):

        column = X_train[:, j]

        with np.errstate(all="ignore"):
            median = np.nanmedian(column)

        if np.isfinite(median):
            medians[j] = median
        else:
            medians[j] = 0.0

    # --------------------------------------------------
    # 7. Impute missing values in chunks
    # --------------------------------------------------

    print("\nSTEP 7: Imputing missing values...")

    for start in range(0, train_count, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, train_count)
        block = X_train[start:end]

        for j in range(feature_count):
            column = block[:, j]
            missing = ~np.isfinite(column)
            column[missing] = medians[j]

    for start in range(0, test_count, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, test_count)
        block = X_test[start:end]

        for j in range(feature_count):
            column = block[:, j]
            missing = ~np.isfinite(column)
            column[missing] = medians[j]

    X_train.flush()
    X_test.flush()

    # --------------------------------------------------
    # 8. Fit scaler using training data only
    # --------------------------------------------------

    print("\nSTEP 8: Fitting StandardScaler...")

    scaler = StandardScaler()

    for start in range(0, train_count, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, train_count)

        scaler.partial_fit(X_train[start:end])

    print("Scaling training data...")

    for start in range(0, train_count, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, train_count)

        X_train[start:end] = scaler.transform(
            X_train[start:end]
        )

    print("Scaling testing data...")

    for start in range(0, test_count, CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, test_count)

        X_test[start:end] = scaler.transform(
            X_test[start:end]
        )

    X_train.flush()
    X_test.flush()

    # --------------------------------------------------
    # 9. Save final datasets
    # --------------------------------------------------

    print("\nSTEP 9: Saving processed datasets...")

    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        X=X_train,
        y=y_train,
    )

    np.savez_compressed(
        OUTPUT_DIR / "test.npz",
        X=X_test,
        y=y_test,
    )

    joblib.dump(
        {
            "scaler": scaler,
            "medians": medians,
            "feature_columns": feature_columns,
        },
        OUTPUT_DIR / "preprocessor.joblib",
    )

    # --------------------------------------------------
    # 10. Save experiment summary
    # --------------------------------------------------

    summary = {
        "dataset": "CIC-IDS2017 recovered CSV",
        "source": INPUT_CSV.name,
        "sampling": {
            "method": "All attacks plus random benign sample",
            "benign_records": 194861,
            "random_state": RANDOM_STATE,
        },
        "records": {
            "total": total_rows,
            "training": train_count,
            "testing": test_count,
        },
        "features": {
            "original": len(columns) - 1,
            "removed_constant": CONSTANT_COLUMNS,
            "removed_duplicate": DUPLICATE_COLUMNS,
            "retained": feature_columns,
            "count": feature_count,
        },
        "training_labels": {
            "benign": int(np.sum(y_train == 0)),
            "attack": int(np.sum(y_train == 1)),
        },
        "testing_labels": {
            "benign": int(np.sum(y_test == 0)),
            "attack": int(np.sum(y_test == 1)),
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
    }

    with open(
        OUTPUT_DIR / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    # --------------------------------------------------
    # 11. Remove temporary files
    # --------------------------------------------------

    print("\nSTEP 10: Removing temporary arrays...")

    del X_train, X_test
    gc.collect()

    train_path.unlink()
    test_path.unlink()

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
    print("Training records:", train_count)
    print("Testing records:", test_count)
    print("Features:", feature_count)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
