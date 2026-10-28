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

def load_validation_data():
    """Load server-side validation records reserved from client training."""
    with np.load(PROCESSED / "validation_indices.npz") as data:
        indices = data["indices"].copy()

    with np.load(PROCESSED / "train.npz") as data:
        X = torch.from_numpy(data["X"][indices].copy())
        y = torch.from_numpy(data["y"][indices].copy()).float()

    return X, y
def get_parameters(model):
    """Model weights as a list of NumPy arrays (what Flower sends around)."""
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def set_parameters(model, parameters):
    """Load a list of NumPy arrays back into the model."""
    keys = model.state_dict().keys()
    state = OrderedDict((k, torch.tensor(v)) for k, v in zip(keys, parameters))
    model.load_state_dict(state, strict=True)


def local_train(model, loader, epochs=1, lr=1e-3):
    """Train on this client's data for a few epochs. Returns the last loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    loss = None
    for _ in range(epochs):
        loss = train_one_epoch(model, loader, optimizer, loss_fn)
    return loss


if __name__ == "__main__":
    torch.manual_seed(42)

    # Test 1: weights survive a get -> set round trip.
    model_a, model_b = IDSNet(), IDSNet()
    set_parameters(model_b, get_parameters(model_a))
    sample = torch.randn(4, 122)
    same = torch.allclose(model_a(sample), model_b(sample))
    print("Weights round trip OK:", same)

    # Test 2: a client can load its data and train for one epoch.
    for partition in ("iid", "non_iid"):
        loader, n = load_client_loader(0, partition)
        loss = local_train(IDSNet(), loader, epochs=1)
        print(f"Client 0 ({partition}): {n} records, 1-epoch loss {loss:.4f}")