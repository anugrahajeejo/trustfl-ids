
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

INPUT_PATH = DATA_DIR / "train.npz"
OUTPUT_TRAIN = DATA_DIR / "train_trust.npz"
OUTPUT_VALIDATION = DATA_DIR / "validation.npz"

VALIDATION_SIZE = 0.10
RANDOM_STATE = 42


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {INPUT_PATH}"
        )

    with np.load(INPUT_PATH) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

    indices = np.arange(len(y))

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Save the reduced training set for the trust-based experiment.
    np.savez_compressed(
        OUTPUT_TRAIN,
        X=X[train_indices],
        y=y[train_indices],
    )

    # Save validation data separately for scoring client models.
    np.savez_compressed(
        OUTPUT_VALIDATION,
        X=X[validation_indices],
        y=y[validation_indices],
    )

    print("CIC-IDS2017 validation split created successfully.")
    print(f"Original training records: {len(y):,}")
    print(f"New training records: {len(train_indices):,}")
    print(f"Validation records: {len(validation_indices):,}")
    print(f"Features: {X.shape[1]}")

    print(
        "Training attack rate: "
        f"{np.mean(y[train_indices] == 1):.4f}"
    )
    print(
        "Validation attack rate: "
        f"{np.mean(y[validation_indices] == 1):.4f}"
    )

    print(f"\nTraining data: {OUTPUT_TRAIN}")
    print(f"Validation data: {OUTPUT_VALIDATION}")


if __name__ == "__main__":
    main()