from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

NUM_CLIENTS = 5
SEED = 42
ALPHA = 0.5       # smaller = more uneven (non-IID)
MIN_SIZE = 200    # every client must get at least this many records


def iid_partition(num_records, num_clients, seed):
    """Shuffle all row numbers, then deal them out evenly."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(num_records)
    return [np.sort(part) for part in np.array_split(shuffled, num_clients)]


def dirichlet_partition(y, num_clients, alpha, seed, min_size=MIN_SIZE):
    """Uneven split: for each class (normal/attack), randomly decide what
    share of it each client gets. Retries until no client is too small."""
    rng = np.random.default_rng(seed)
    while True:
        client_indices = [[] for _ in range(num_clients)]
        for label in np.unique(y):
            rows = np.where(y == label)[0]
            rng.shuffle(rows)
            shares = rng.dirichlet(alpha * np.ones(num_clients))
            cut_points = (np.cumsum(shares) * len(rows)).astype(int)[:-1]
            for client, part in enumerate(np.split(rows, cut_points)):
                client_indices[client].extend(part.tolist())
        if min(len(c) for c in client_indices) >= min_size:
            break
    return [np.sort(np.array(c)) for c in client_indices]


def describe(name, parts, y):
    print(f"\n{name}")
    print(f"{'client':>7} {'records':>9} {'attack %':>9}")
    for i, rows in enumerate(parts):
        attack_share = 100 * y[rows].mean()
        print(f"{i:>7} {len(rows):>9} {attack_share:>8.1f}%")


def save(filename, parts):
    np.savez(PROCESSED / filename, **{f"client_{i}": p for i, p in enumerate(parts)})


def main():
    y = np.load(PROCESSED / "train.npz")["y"]

    iid = iid_partition(len(y), NUM_CLIENTS, SEED)
    non_iid = dirichlet_partition(y, NUM_CLIENTS, ALPHA, SEED)

    # Safety check: every row is used exactly once.
    for parts in (iid, non_iid):
        assert sorted(np.concatenate(parts).tolist()) == list(range(len(y)))

    describe("IID split", iid, y)
    describe(f"Non-IID split (alpha={ALPHA})", non_iid, y)

    save("partition_iid.npz", iid)
    save("partition_non_iid.npz", non_iid)
    print("\nSaved partition_iid.npz and partition_non_iid.npz in", PROCESSED)


if __name__ == "__main__":
    main()