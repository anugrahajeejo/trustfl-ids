
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

with np.load(DATA / "train.npz") as data:
    y_train = data["y"].copy()

with np.load(DATA / "test.npz") as data:
    y_test = data["y"].copy()

with np.load(DATA / "validation_indices.npz") as data:
    validation = data["indices"].copy()

print("========== DATASET SIZES ==========")
print("Training dataset:", len(y_train))
print("Validation dataset:", len(validation))
print("Official test dataset:", len(y_test))

print("\n========== CLASS DISTRIBUTION ==========")
print(
    "Training - Normal:",
    int((y_train == 0).sum()),
    "Attack:",
    int((y_train == 1).sum()),
)
print(
    "Validation - Normal:",
    int((y_train[validation] == 0).sum()),
    "Attack:",
    int((y_train[validation] == 1).sum()),
)
print(
    "Official test - Normal:",
    int((y_test == 0).sum()),
    "Attack:",
    int((y_test == 1).sum()),
)

for partition_name in ["iid", "non_iid"]:
    path = DATA / f"partition_{partition_name}.npz"

    print(f"\n========== {partition_name.upper()} PARTITION ==========")

    if not path.exists():
        print("Partition file not found:", path)
        continue

    with np.load(path) as parts:
        all_client_rows = np.concatenate([
            parts[key] for key in parts.files
        ])

    overlap = np.intersect1d(
        all_client_rows, validation
    )

    print("Client training records:", len(all_client_rows))
    print("Unique client training records:", len(np.unique(all_client_rows)))
    print("Validation records used in client training:", len(overlap))

    if len(overlap) == 0:
        print("PASS: No validation leakage detected.")
    else:
        print("WARNING: Validation data overlaps with client training!")

print("\n========== EXPECTED PARTITION CHECK ==========")
expected_client_records = len(y_train) - len(validation)

print("Expected client training records:", expected_client_records)
