
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import IDSNet
from train_mlp import train_one_epoch

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

BATCH_SIZE = 256

# Differential Privacy settings
DP_MAX_GRAD_NORM = 1.0
DP_NOISE_MULTIPLIER = 1.0
DP_DELTA = 1e-5


def load_client_loader(client_id, partition="iid", batch_size=256, seed=42):
    """Load only the selected client's training records."""

    partition_path = PROCESSED / f"partition_{partition}.npz"
    train_path = PROCESSED / "train.npz"

    with np.load(partition_path) as partitions:
        rows = partitions[f"client_{client_id}"].copy()

    with np.load(train_path) as data:
        X = torch.from_numpy(data["X"][rows].copy())
        y = torch.from_numpy(data["y"][rows].copy()).float()

    generator = torch.Generator().manual_seed(seed + client_id)

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    return loader, len(rows)



def load_client_loader(client_id, partition="iid", batch_size=256, seed=42):
    """Load the selected client's seed-specific training records."""

    partition_path = (
        PROCESSED / f"partition_{partition}_seed_{seed}.npz"
    )

    train_path = PROCESSED / "train.npz"

    if not partition_path.exists():
        raise FileNotFoundError(
            f"Partition file not found: {partition_path}"
        )

    with np.load(partition_path) as partitions:
        rows = partitions[f"client_{client_id}"].copy()

    with np.load(train_path) as data:
        X = torch.from_numpy(data["X"][rows].copy())
        y = torch.from_numpy(data["y"][rows].copy()).float()

    generator = torch.Generator().manual_seed(seed + client_id)

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    return loader, len(rows)



def get_parameters(model):
    """Convert model weights into NumPy arrays."""

    return [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]


def set_parameters(model, parameters):
    """Load NumPy arrays into the model."""

    keys = model.state_dict().keys()

    state = OrderedDict(
        (k, torch.tensor(v))
        for k, v in zip(keys, parameters)
    )

    model.load_state_dict(state, strict=True)


def local_train(model, loader, epochs=1, lr=1e-3):
    """Original non-private local training for FedAvg."""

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


def local_train_dp(
    private_model,
    optimizer,
    private_loader,
    epochs=1,
):
    """Train using an already prepared Opacus private model."""

    loss_fn = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_items = 0

    for _ in range(epochs):
        private_model.train()

        for X_batch, y_batch in private_loader:

            optimizer.zero_grad()

            logits = private_model(X_batch)
            loss = loss_fn(logits, y_batch)

            loss.backward()
            optimizer.step()

            batch_size = len(y_batch)

            total_loss += loss.item() * batch_size
            total_items += batch_size

    average_loss = total_loss / max(total_items, 1)

    return average_loss


if __name__ == "__main__":

    torch.manual_seed(42)

    model_a = IDSNet()
    model_b = IDSNet()

    set_parameters(model_b, get_parameters(model_a))

    sample = torch.randn(4, 122)

    same = torch.allclose(
        model_a(sample),
        model_b(sample),
    )

    print("Weights round trip OK:", same)

    for partition in ("iid", "non_iid"):

        loader, n = load_client_loader(0, partition)

        loss = local_train(
            IDSNet(),
            loader,
            epochs=1,
        )

        print(
            f"FedAvg client 0 ({partition}): "
            f"{n} records, loss {loss:.4f}"
        )
