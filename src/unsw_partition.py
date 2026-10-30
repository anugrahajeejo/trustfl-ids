
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"


def main():
    data = np.load(DATA_DIR / "train.npz")

    y = data["y"].astype(np.int64)
    indices = np.arange(len(y))

    # Divide the training records equally among 3 clients.
    client_0, remaining = train_test_split(
        indices,
        test_size=2 / 3,
        random_state=42,
        stratify=y,
    )

    client_1, client_2 = train_test_split(
        remaining,
        test_size=0.5,
        random_state=42,
        stratify=y[remaining],
    )

    np.savez_compressed(
        DATA_DIR / "partition_iid.npz",
        client_0=client_0,
        client_1=client_1,
        client_2=client_2,
    )

    print("UNSW-NB15 IID partitioning completed!")

    for client_id, client_indices in enumerate(
        [client_0, client_1, client_2]
    ):
        labels = y[client_indices]

        print(f"\nClient {client_id}")
        print("Total records:", len(client_indices))
        print("Normal records:", np.sum(labels == 0))
        print("Attack records:", np.sum(labels == 1))


if __name__ == "__main__":
    main()
