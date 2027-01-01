
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

NUM_CLIENTS = 3
SEED = 42
ALPHA = 0.5
MIN_SIZE = 200
VALIDATION_FRACTION = 0.15


def iid_partition(num_records, num_clients, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(num_records)

    return [
        np.sort(part)
        for part in np.array_split(shuffled, num_clients)
    ]


def dirichlet_partition(y, num_clients, alpha, seed, min_size=MIN_SIZE):
    rng = np.random.default_rng(seed)

    while True:
        client_indices = [[] for _ in range(num_clients)]

        for label in np.unique(y):
            rows = np.where(y == label)[0]
            rng.shuffle(rows)

            shares = rng.dirichlet(alpha * np.ones(num_clients))
            cut_points = (
                np.cumsum(shares) * len(rows)
            ).astype(int)[:-1]

            for client, part in enumerate(np.split(rows, cut_points)):
                client_indices[client].extend(part.tolist())

        if min(len(c) for c in client_indices) >= min_size:
            break

    return [
        np.sort(np.asarray(c, dtype=int))
        for c in client_indices
    ]


def describe(name, parts, y):
    print(f"\n{name}")
    print(f"{'Client':>8} {'Records':>10} {'Attack %':>10}")

    for i, rows in enumerate(parts):
        attack_share = 100 * y[rows].mean()

        print(
            f"{i:>8} {len(rows):>10} "
            f"{attack_share:>9.2f}%"
        )


def save_partitions(filename, parts):
    PROCESSED.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        PROCESSED / filename,
        **{
            f"client_{i}": rows
            for i, rows in enumerate(parts)
        },
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid", "both"],
        default="both",
    )

    args = parser.parse_args()
    seed = args.seed

    train_path = PROCESSED / "train.npz"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing training data: {train_path}"
        )

    data = np.load(train_path)
    y = data["y"]

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(y))

    validation_size = int(
        len(y) * VALIDATION_FRACTION
    )

    validation_indices = np.sort(
        shuffled[:validation_size]
    )

    client_training_indices = np.sort(
        shuffled[validation_size:]
    )

    y_client = y[client_training_indices]

    if args.partition == "both":
        np.savez_compressed(
            PROCESSED / "validation_indices.npz",
            indices=validation_indices,
        )

    if args.partition in ("iid", "both"):
        iid_local = iid_partition(
            len(client_training_indices),
            NUM_CLIENTS,
            seed,
        )

        iid = [
            np.sort(client_training_indices[rows])
            for rows in iid_local
        ]

        assigned = np.concatenate(iid)

        assert len(assigned) == len(client_training_indices)
        assert len(np.unique(assigned)) == len(assigned)
        assert np.array_equal(
            np.sort(assigned),
            client_training_indices,
        )

        assert np.intersect1d(
            assigned, validation_indices
        ).size == 0

        describe("IID partition", iid, y)
        save_partitions(
            f"partition_iid_seed_{seed}.npz",
            iid,
        )

        if seed == SEED:
            save_partitions("partition_iid.npz", iid)

    if args.partition in ("non_iid", "both"):
        non_iid_local = dirichlet_partition(
            y_client,
            NUM_CLIENTS,
            ALPHA,
            seed,
        )

        non_iid = [
            np.sort(client_training_indices[rows])
            for rows in non_iid_local
        ]

        assigned = np.concatenate(non_iid)

        assert len(assigned) == len(client_training_indices)
        assert len(np.unique(assigned)) == len(assigned)
        assert np.array_equal(
            np.sort(assigned),
            client_training_indices,
        )

        assert np.intersect1d(
            assigned, validation_indices
        ).size == 0

        describe(
            f"Non-IID partition (alpha={ALPHA})",
            non_iid,
            y,
        )

        save_partitions(
            f"partition_non_iid_seed_{seed}.npz",
            non_iid,
        )

        if seed == SEED:
            save_partitions("partition_non_iid.npz", non_iid)

    print("\nSeed:", seed)
    print("Validation records:", len(validation_indices))
    print("Client training records:", len(client_training_indices))
    print("Partition generation completed.")
    print("Output directory:", PROCESSED)


if __name__ == "__main__":
    main()
