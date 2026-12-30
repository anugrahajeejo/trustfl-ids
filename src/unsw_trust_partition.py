
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"

TRAIN_PATH = DATA_DIR / "train_trust.npz"
OUTPUT_PATH = DATA_DIR / "trust_partition_iid.npz"

NUM_CLIENTS = 3
SEED = 42


def main():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Will not overwrite: {OUTPUT_PATH}"
        )

    with np.load(TRAIN_PATH) as data:
        y = data["y"]

    all_indices = np.arange(len(y))

    remaining_indices = all_indices.copy()
    partitions = {}

    for client_id in range(NUM_CLIENTS - 1):

        remaining_clients = NUM_CLIENTS - client_id

        client_indices, remaining_indices = train_test_split(
            remaining_indices,
            test_size=(
                (remaining_clients - 1) / remaining_clients
            ),
            random_state=SEED + client_id,
            stratify=y[remaining_indices],
        )

        partitions[f"client_{client_id}"] = client_indices

    partitions["client_2"] = remaining_indices

    np.savez_compressed(
        OUTPUT_PATH,
        **partitions,
    )

    print("\n========== UNSW IID TRUST PARTITIONS ==========")

    combined = []

    for client_id in range(NUM_CLIENTS):

        indices = partitions[f"client_{client_id}"]
        labels = y[indices]

        combined.extend(indices.tolist())

        print(f"\nClient {client_id}")
        print("Records:", len(indices))
        print("Normal:", int((labels == 0).sum()))
        print("Attacks:", int((labels == 1).sum()))
        print(
            "Attack rate:",
            f"{(labels == 1).mean() * 100:.2f}%"
        )

    assert len(combined) == len(y)
    assert len(set(combined)) == len(y)
    assert set(combined) == set(all_indices)

    print("\nPartition integrity checks passed.")
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
