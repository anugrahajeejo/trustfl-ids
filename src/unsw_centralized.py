
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from unsw_fl_common import create_model, load_test_data


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

EPOCHS = 6
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
SEED = 42


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading UNSW-NB15 training data...")

    train = np.load(DATA_DIR / "train.npz")

    X_train = torch.from_numpy(train["X"])
    y_train = torch.from_numpy(train["y"]).float()

    X_test, y_test = load_test_data()

    print("Training records:", len(y_train))
    print("Testing records:", len(y_test))
    print("Input features:", X_train.shape[1])

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = create_model()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    print("\nTraining centralized MLP...")

    for epoch in range(1, EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_records = 0

        for X_batch, y_batch in loader:
            optimizer.zero_grad()

            logits = model(X_batch)
            loss = loss_fn(logits, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            total_records += len(y_batch)

        average_loss = total_loss / total_records

        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

    print("\nEvaluating centralized model...")

    model.eval()

    with torch.no_grad():
        logits = model(X_test)

    predictions = (logits > 0).int().numpy()
    actual = y_test.int().numpy()

    accuracy = accuracy_score(actual, predictions)
    precision = precision_score(
        actual, predictions, zero_division=0
    )
    recall = recall_score(
        actual, predictions, zero_division=0
    )
    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    cm = confusion_matrix(actual, predictions)

    results = {
        "dataset": "UNSW-NB15",
        "model": "Centralized MLP",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    torch.save(
        model.state_dict(),
        MODEL_DIR / "unsw_centralized.pt",
    )

    with open(
        RESULTS_DIR / "unsw_centralized_metrics.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\n========== CENTRALIZED UNSW-NB15 RESULTS ==========")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)

    print("\nCentralized training completed!")
    print("Model saved: models/unsw_centralized.pt")
    print("Metrics saved: results/unsw_centralized_metrics.json")


if __name__ == "__main__":
    main()
