
import json
from pathlib import Path

import numpy as np
import torch

from model import IDSNet
from train_mlp import load_data, evaluate

ROOT = Path(__file__).resolve().parents[1]

# Load the Differential Privacy global model
MODEL_PATH = ROOT / "models" / "federated_dp_iid.pt"

# Save DP evaluation results separately
RESULTS_PATH = ROOT / "results" / "federated_dp_iid_metrics.json"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"DP model not found: {MODEL_PATH}")

    # Load NSL-KDD test dataset
    _, _, X_test, y_test = load_data()

    # Load the trained DP model
    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)

    # Evaluate model performance
    metrics = {
        "model": "Federated MLP with Differential Privacy (FedAvg)",
        "dataset": "NSL-KDD",
        "test_records": len(y_test),
        **evaluate(model, X_test, y_test),
    }

    # Save results
    with open(RESULTS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- DP FEDERATED MODEL RESULTS ---")
    print(f"Test records: {metrics['test_records']}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")

    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print(f"\nSaved metrics to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
