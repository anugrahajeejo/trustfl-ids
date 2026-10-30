
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import IDSNet


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"

BATCH_SIZE = 256
EPOCHS = 2
LEARNING_RATE = 1e-3
SEED = 42


def load_client_data(client_id):
    data = np.load(DATA_DIR / "train.npz")
    partitions = np.load(DATA_DIR / "partition_iid.npz")

    X = data["X"]
    y = data["y"]

    indices = partitions[f"client_{client_id}"]

    X_client = torch.from_numpy(X[indices])
    y_client = torch.from_numpy(y[indices]).float()

    return X_client, y_client


def load_test_data():
    data = np.load(DATA_DIR / "test.npz")

    X_test = torch.from_numpy(data["X"])
    y_test = torch.from_numpy(data["y"]).float()

    return X_test, y_test


def create_model():
    return IDSNet(input_features=194)


def get_parameters(model):
    return [
        val.cpu().numpy().copy()
        for val in model.state_dict().values()
    ]


def set_parameters(model, parameters):
    state_dict = model.state_dict()

    new_state_dict = {
        key: torch.tensor(value)
        for key, value in zip(state_dict.keys(), parameters)
    }

    model.load_state_dict(new_state_dict, strict=True)


def train_local_model(model, X, y):
    torch.manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    total_loss = 0.0
    total_items = 0

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        epoch_items = 0

        for X_batch, y_batch in loader:
            optimizer.zero_grad()

            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(y_batch)
            epoch_items += len(y_batch)

        average_loss = epoch_loss / epoch_items
        total_loss += average_loss
        total_items += 1

        print(
            f"Local epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    return total_loss / total_items
