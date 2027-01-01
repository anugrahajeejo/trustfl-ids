
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import IDSNet
from train_mlp import load_data, train_one_epoch, evaluate

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("Loading NSL-KDD data...")

    X_train, y_train, X_test, y_test = load_data()

    # Load the exact validation indices used by federated learning.
    with np.load(ROOT / "data" / "processed" / "validation_indices.npz") as data:
        validation_indices = data["indices"].copy()

    # Exclude validation records from centralized training.
    training_mask = np.ones(len(y_train), dtype=bool)
    training_mask[validation_indices] = False

    X_train = X_train[training_mask]
    y_train = y_train[training_mask]

    print("Centralized training records:", len(y_train))
    print("Validation records excluded:", len(validation_indices))
    print("Official test records:", len(y_test))

    model = IDSNet(input_features=X_train.shape[1])

    loader = DataLoader(
        TensorDataset(
            torch.as_tensor(X_train, dtype=torch.float32),
            torch.as_tensor(y_train, dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    print("\nTraining fair centralized MLP...")

    for epoch in range(20):
        loss = train_one_epoch(
            model,
            loader,
            optimizer,
            loss_fn,
        )
        print(f"Epoch {epoch + 1}/20 - Loss: {loss:.4f}")

    print("\nEvaluating on official KDDTest+...")

    metrics = {
        "model": "Centralized MLP - Fair Comparison",
        "dataset": "NSL-KDD",
        "training_records": len(y_train),
        "validation_records_excluded": len(validation_indices),
        "test_records": len(y_test),
        "epochs": 20,
        "batch_size": 256,
        "learning_rate": 0.001,
        **evaluate(model, X_test, y_test),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        MODEL_DIR / "mlp_centralised_fair.pt",
    )

    with open(
        RESULTS_DIR / "mlp_centralised_fair_metrics.json",
        "w",
    ) as file:
        json.dump(metrics, file, indent=2)

    print("\n========== FAIR CENTRALIZED RESULTS ==========")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")

    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print("\nFair centralized model and metrics saved.")

if __name__ == "__main__":
    main()
