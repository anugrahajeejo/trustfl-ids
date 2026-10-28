
import json
from pathlib import Path

import numpy as np
import torch

from model import IDSNet
from train_mlp import load_data, train_one_epoch, evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("Loading processed NSL-KDD data...")
    X_train, y_train, X_test, y_test = load_data()

    print(f"Training records: {len(y_train)}")
    print(f"Test records: {len(y_test)}")
    print(f"Features: {X_train.shape[1]}")

    model = IDSNet(input_features=X_train.shape[1])

    # Train the centralized MLP for 20 epochs.
    print("\nTraining centralized MLP...")
    train_one_epoch_fn = train_one_epoch

    from torch.utils.data import DataLoader, TensorDataset
    from torch import nn

    X_train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.as_tensor(y_train, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        loss = train_one_epoch_fn(model, loader, optimizer, loss_fn)
        print(f"Epoch {epoch + 1}/20 - Loss: {loss:.4f}")

    print("\nEvaluating centralized MLP...")
    metrics = {
        "model": "Centralized MLP",
        "dataset": "NSL-KDD",
        "test_records": len(y_test),
        **evaluate(model, X_test, y_test),
    }

    torch.save(model.state_dict(), MODEL_DIR / "mlp_centralised.pt")

    output_path = RESULTS_DIR / "mlp_centralised_metrics.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\n--- CENTRALIZED MLP RESULTS ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()