
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

TRAIN_PATH = DATA_DIR / "train_trust.npz"
IID_PATH = DATA_DIR / "trust_partition_iid.npz"
NON_IID_PATH = DATA_DIR / "trust_partition_non_iid.npz"

NUM_CLIENTS = 3
RANDOM_STATE = 42
DIRICHLET_ALPHA = 0.5


def create_iid_partition(y):
    indices = np.arange(len(y))

    client_indices = train_test_split(
        indices,
        test_size=0.0,
        random_state=RANDOM_STATE,
    ) if False else None

    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(indices)

    partitions = np.array_split(indices, NUM_CLIENTS)

    return [
        np.asarray(partition, dtype=np.int64)
        for partition in partitions
    ]


def create_non_iid_partition(y):
    rng = np.random.default_rng(RANDOM_STATE)
    client_indices = [[] for _ in range(NUM_CLIENTS)]

    for label in np.unique(y):
        label_indices = np.where(y == label)[0]
        rng.shuffle(label_indices)

        proportions = rng.dirichlet(
            np.full(NUM_CLIENTS, DIRICHLET_ALPHA)
        )

        counts = (
            proportions * len(label_indices)
        ).astype(int)

        counts[-1] = len(label_indices) - counts[:-1].sum()

        start = 0

        for client_id, count in enumerate(counts):
            client_indices[client_id].extend(
                label_indices[start:start + count].tolist()
            )
            start += count

    result = []

    for indices in client_indices:
        indices = np.asarray(indices, dtype=np.int64)
        rng.shuffle(indices)
        result.append(indices)

    return result


def save_partition(path, partitions, y, name):
    np.savez_compressed(
        path,
        client_indices=np.array(partitions, dtype=object),
    )

    print(f"\n{name} partition:")
    for client_id, indices in enumerate(partitions):
        attack_rate = float(np.mean(y[indices] == 1))

        print(
            f"Client {client_id}: "
            f"{len(indices):,} records, "
            f"attack rate = {attack_rate:.4f}"
        )

    print(f"Saved to: {path}")


def main():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    with np.load(TRAIN_PATH) as data:
        y = data["y"].astype(np.int64)

    iid_partitions = create_iid_partition(y)
    non_iid_partitions = create_non_iid_partition(y)

    save_partition(IID_PATH, iid_partitions, y, "IID")
    save_partition(NON_IID_PATH, non_iid_partitions, y, "Non-IID")


if __name__ == "__main__":
    main()
