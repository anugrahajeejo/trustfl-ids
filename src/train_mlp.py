import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import IDSNet

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 42
EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 1e-3


def load_data():
    train = np.load(DATA_DIR / "train.npz")
    test = np.load(DATA_DIR / "test.npz")
    X_train = torch.from_numpy(train["X"])
    y_train = torch.from_numpy(train["y"]).float()
    X_test = torch.from_numpy(test["X"])
    y_test = torch.from_numpy(test["y"]).float()
    return X_train, y_train, X_test, y_test


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training data. Returns the average loss."""
    model.train()
    total_loss, total_items = 0.0, 0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        total_items += len(y_batch)
    return total_loss / total_items


def evaluate(model, X, y):
    """Score the model on a dataset. Positive logit means 'attack'."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
    predictions = (logits > 0).int().numpy()
    truth = y.int().numpy()
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1_score": float(f1_score(truth, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predictions).tolist(),
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed NSL-KDD data...")
    X_train, y_train, X_test, y_test = load_data()
    print(f"Training records: {len(y_train)}")
    print(f"Test records: {len(y_test)}")
    print(f"Features: {X_train.shape[1]}")

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = IDSNet(input_features=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()

    print("\nTraining centralised MLP...")
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, loader, optimizer, loss_fn)
        print(f"Epoch {epoch:2d}/{EPOCHS}  loss: {loss:.4f}")

    print("\nEvaluating on KDDTest+ ...")
    metrics = {
        "model": "MLP (centralised)",
        "dataset": "NSL-KDD",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        **evaluate(model, X_test, y_test),
    }

    torch.save(model.state_dict(), MODEL_DIR / "mlp_centralised.pt")
    with open(RESULTS_DIR / "mlp_centralised_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- CENTRALISED MLP RESULTS ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))
    print("\nSaved model to models/mlp_centralised.pt")
    print("Saved metrics to results/mlp_centralised_metrics.json")


if __name__ == "__main__":
    main()