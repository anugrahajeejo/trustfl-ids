from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

TRAIN_FILE = DATA_DIR / "train.npz"

NUM_CLIENTS = 3
DIRICHLET_ALPHA = 0.5
SEED = 42


def load_training_labels():
    with np.load(TRAIN_FILE) as data:
        y = data["y"].astype(np.int64).copy()

    print("Training labels loaded.")
    print("Total records:", len(y))
    print("Benign:", np.sum(y == 0))
    print("Attacks:", np.sum(y == 1))

    return y


def create_iid_partitions(y, rng):
    indices = rng.permutation(len(y))
    partitions = np.array_split(indices, NUM_CLIENTS)

    return [
        np.asarray(part, dtype=np.int64)
        for part in partitions
    ]


def create_non_iid_partitions(y, rng):
    partitions = [[] for _ in range(NUM_CLIENTS)]

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)

        proportions = rng.dirichlet(
            np.full(NUM_CLIENTS, DIRICHLET_ALPHA)
        )

        while np.any(proportions * len(label_indices) < 1):
            proportions = rng.dirichlet(
                np.full(NUM_CLIENTS, DIRICHLET_ALPHA)
            )

        split_points = (
            np.cumsum(proportions)[:-1] * len(label_indices)
        ).astype(int)

        client_splits = np.split(
            label_indices, split_points
        )

        for client_id, indices in enumerate(client_splits):
            partitions[client_id].extend(indices.tolist())

    result = []

    for indices in partitions:
        indices = np.asarray(indices, dtype=np.int64)
        rng.shuffle(indices)
        result.append(indices)

    return result


def validate_partitions(partitions, total_records):
    all_indices = np.concatenate(partitions)

    assert len(all_indices) == total_records
    assert len(np.unique(all_indices)) == total_records

    assert np.array_equal(
        np.sort(all_indices),
        np.arange(total_records),
    )

    print("Partition integrity check passed.")


def save_partitions(partitions, y, filename):
    output = DATA_DIR / filename

    np.savez_compressed(
        output,
        client_indices=np.array(partitions, dtype=object),
    )

    print(f"\nSaved: {output}")

    for client_id, indices in enumerate(partitions):
        labels = y[indices]

        benign = np.sum(labels == 0)
        attacks = np.sum(labels == 1)
        attack_rate = np.mean(labels == 1)

        print(
            f"Client {client_id}: "
            f"{len(indices):,} records | "
            f"Benign: {benign:,} | "
            f"Attacks: {attacks:,} | "
            f"Attack rate: {attack_rate:.2%}"
        )


def main():
    rng = np.random.default_rng(SEED)

    y = load_training_labels()

    print("\n========== CREATING IID PARTITIONS ==========")

    iid = create_iid_partitions(y, rng)

    validate_partitions(iid, len(y))

    save_partitions(
        iid, y, "partition_iid.npz"
    )

    print("\n========== CREATING NON-IID PARTITIONS ==========")

    non_iid = create_non_iid_partitions(y, rng)

    validate_partitions(non_iid, len(y))

    save_partitions(
        non_iid, y, "partition_non_iid.npz"
    )

    print("\nAll partitions created successfully.")


if __name__ == "__main__":
    main()