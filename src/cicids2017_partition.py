
from pathlib import Path

import numpy as np


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

TRAIN_FILE = DATA_DIR / "train.npz"

NUM_CLIENTS = 3
DIRICHLET_ALPHA = 0.5
SEED = 42


def load_training_data():
    data = np.load(TRAIN_FILE)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64).reshape(-1)

    print("Training data loaded")
    print("Features:", X.shape)
    print("Labels:", y.shape)
    print("Classes:", np.unique(y))

    return X, y


def create_iid_partitions(y, num_clients, rng):
    """Randomly distribute records among clients."""
    indices = rng.permutation(len(y))
    partitions = np.array_split(indices, num_clients)

    return [part.astype(np.int64) for part in partitions]


def create_non_iid_partitions(
    y, num_clients, alpha, rng
):
    """Create label-skewed partitions using a Dirichlet distribution."""
    partitions = [[] for _ in range(num_clients)]

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)

        proportions = rng.dirichlet(
            np.full(num_clients, alpha)
        )

        # Avoid assigning every example of a class to one client
        # when possible, so each client can train on both classes.
        while np.any(proportions * len(label_indices) < 1):
            proportions = rng.dirichlet(
                np.full(num_clients, alpha)
            )

        split_points = (
            np.cumsum(proportions)[:-1] * len(label_indices)
        ).astype(int)

        client_splits = np.split(
            label_indices, split_points
        )

        for client_id, client_indices in enumerate(client_splits):
            partitions[client_id].extend(
                client_indices.tolist()
            )

    result = []

    for client_indices in partitions:
        rng.shuffle(client_indices)
        result.append(
            np.asarray(client_indices, dtype=np.int64)
        )

    return result


def save_partitions(X, y, partitions, filename):
    output = DATA_DIR / filename

    partition_arrays = [
        np.asarray(indices, dtype=np.int64)
        for indices in partitions
    ]

    np.savez_compressed(
        output,
        X=X,
        y=y,
        client_indices=np.array(
            partition_arrays, dtype=object
        ),
    )

    print(f"\nSaved: {output}")

    for client_id, indices in enumerate(partition_arrays):
        client_labels = y[indices]
        attack_rate = np.mean(client_labels == 1)

        print(
            f"Client {client_id + 1}: "
            f"{len(indices):,} records | "
            f"Benign: {np.sum(client_labels == 0):,} | "
            f"Attack: {np.sum(client_labels == 1):,} | "
            f"Attack rate: {attack_rate:.2%}"
        )


def validate_partitions(partitions, total_records):
    all_indices = np.concatenate(partitions)

    assert len(all_indices) == total_records, (
        "Some records are missing or duplicated."
    )

    assert len(np.unique(all_indices)) == total_records, (
        "Some records appear in multiple clients."
    )

    assert np.array_equal(
        np.sort(all_indices),
        np.arange(total_records),
    ), "Partition indices are incomplete."

    print("Partition integrity check passed.")


def main():
    rng = np.random.default_rng(SEED)
    X, y = load_training_data()

    iid = create_iid_partitions(
        y, NUM_CLIENTS, rng
    )

    validate_partitions(iid, len(y))

    save_partitions(
        X, y, iid, "partition_iid.npz"
    )

    non_iid = create_non_iid_partitions(
        y,
        NUM_CLIENTS,
        DIRICHLET_ALPHA,
        rng,
    )

    validate_partitions(non_iid, len(y))

    save_partitions(
        X, y, non_iid, "partition_non_iid.npz"
    )


if __name__ == "__main__":
    main()
