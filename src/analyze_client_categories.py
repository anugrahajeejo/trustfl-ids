
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "KDDTrain+.txt"


def main():
    print("Loading original NSL-KDD attack categories...")

    categories = (
        pd.read_csv(RAW, header=None, usecols=[41])[41]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
        .to_numpy()
    )

    train = np.load(PROCESSED / "train.npz")
    labels = train["y"]

    if len(categories) != len(labels):
        raise ValueError(
            "Raw categories and processed training rows do not match."
        )

    print("Training records:", len(categories))

    for partition_name in [
        "partition_iid.npz",
        "partition_non_iid.npz",
    ]:
        print("\n" + "=" * 65)
        print(partition_name.upper())
        print("=" * 65)

        data = np.load(PROCESSED / partition_name)

        for client_id in range(3):
            rows = data[f"client_{client_id}"]
            client_categories = categories[rows]

            counts = pd.Series(client_categories).value_counts()

            print(f"\nCLIENT {client_id}")
            print("Total records:", len(rows))
            print(
                "Normal records:",
                int(np.sum(labels[rows] == 0))
            )
            print(
                "Attack records:",
                int(np.sum(labels[rows] == 1))
            )
            print(
                "Attack percentage:",
                f"{100 * np.mean(labels[rows]):.2f}%"
            )

            print("\nAttack category counts:")
            print(counts.drop(labels="normal", errors="ignore").to_string())

            all_attack_categories = set(categories) - {"normal"}
            missing = sorted(
                all_attack_categories - set(client_categories)
            )

            print("\nAttack categories absent from this client:")
            print(missing)

    print("\nAnalysis completed. No files or models modified.")


if __name__ == "__main__":
    main()
