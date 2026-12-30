
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"

TRAIN_PATH = DATA_DIR / "train.npz"
TRUST_TRAIN_PATH = DATA_DIR / "train_trust.npz"
VALIDATION_PATH = DATA_DIR / "validation.npz"


def main():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if TRUST_TRAIN_PATH.exists() or VALIDATION_PATH.exists():
        raise FileExistsError(
            "Validation output already exists. "
            "Will not overwrite existing data."
        )

    print("Loading original UNSW-NB15 training data...")

    with np.load(TRAIN_PATH) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

    indices = np.arange(len(y))

    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.10,
        random_state=42,
        stratify=y,
    )

    X_trust = X[train_indices]
    y_trust = y[train_indices]

    X_validation = X[validation_indices]
    y_validation = y[validation_indices]

    np.savez_compressed(
        TRUST_TRAIN_PATH,
        X=X_trust,
        y=y_trust,
    )

    np.savez_compressed(
        VALIDATION_PATH,
        X=X_validation,
        y=y_validation,
    )

    print("\n========== VALIDATION SPLIT RESULTS ==========")

    print("\nTrust training:")
    print("Records:", len(y_trust))
    print("Normal:", int((y_trust == 0).sum()))
    print("Attacks:", int((y_trust == 1).sum()))

    print("\nValidation:")
    print("Records:", len(y_validation))
    print("Normal:", int((y_validation == 0).sum()))
    print("Attacks:", int((y_validation == 1).sum()))

    print("\nOriginal test dataset remains unchanged.")
    print("Trust training saved:", TRUST_TRAIN_PATH)
    print("Validation saved:", VALIDATION_PATH)

    print("\nUNSW-NB15 validation split completed!")


if __name__ == "__main__":
    main()
