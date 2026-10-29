
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import IDSNet
from train_mlp import train_one_epoch


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

INPUT_FEATURES = 69
NUM_CLIENTS = 3


def create_model():
    """Create an IDS neural network for 69 CIC-IDS2017 features."""
    return IDSNet(input_features=INPUT_FEATURES)


def load_client_loader(
    client_id,
    partition="iid",
    batch_size=512,
    seed=42,
):
    """Load one client's CIC-IDS2017 training data."""

    if client_id not in range(NUM_CLIENTS):
        raise ValueError("client_id must be 0, 1, or 2")

    if partition not in ("iid", "non_iid"):
        raise ValueError("partition must be 'iid' or 'non_iid'")

    partition_path = DATA_DIR / f"partition_{partition}.npz"
    train_path = DATA_DIR / "train.npz"

    # Load this client's row indices.
    with np.load(partition_path, allow_pickle=True) as data:
        rows = np.asarray(
            data["client_indices"][client_id],
            dtype=np.int64,
        ).copy()

    # Load only this client's records.
    with np.load(train_path) as data:
        X = torch.from_numpy(
            data["X"][rows].astype(np.float32, copy=True)
        )
        y = torch.from_numpy(
            data["y"][rows].astype(np.float32, copy=True).reshape(-1)
        )

    generator = torch.Generator().manual_seed(seed + client_id)

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    return loader, len(rows)


def get_parameters(model):
    """Convert model weights into NumPy arrays for Flower."""
    return [
        value.detach().cpu().numpy().copy()
        for value in model.state_dict().values()
    ]


def set_parameters(model, parameters):
    """Load Flower's parameters into a PyTorch model."""
    keys = model.state_dict().keys()

    state = OrderedDict(
        (key, torch.as_tensor(value).clone())
        for key, value in zip(keys, parameters)
    )

    model.load_state_dict(state, strict=True)


def local_train(model, loader, epochs=1, lr=1e-3):
    """Train a client model locally and return its final epoch loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    loss = None

    for _ in range(epochs):
        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            loss_fn,
        )

    return loss


if __name__ == "__main__":
    torch.manual_seed(42)

    model = create_model()

    sample = torch.randn(4, INPUT_FEATURES)
    output = model(sample)

    print("CIC-IDS2017 model test")
    print("Input shape:", tuple(sample.shape))
    print("Output shape:", tuple(output.shape))

    for partition in ("iid", "non_iid"):
        print(f"\nChecking {partition} partitions...")

        for client_id in range(NUM_CLIENTS):
            loader, count = load_client_loader(
                client_id,
                partition=partition,
            )

            batch_X, batch_y = next(iter(loader))

            print(
                f"Client {client_id}: "
                f"{count:,} records | "
                f"batch shape: {tuple(batch_X.shape)} | "
                f"labels shape: {tuple(batch_y.shape)}"
            )