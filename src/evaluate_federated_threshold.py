
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from model import IDSNet
from train_mlp import load_data

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "federated_iid.pt"
THRESHOLD_PATH = ROOT / "results" / "federated_iid_threshold.json"
RESULTS_PATH = ROOT / "results" / "federated_iid_threshold_test_metrics.json"


def main():
    print("Loading federated model...")

    model = IDSNet()

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    print("Loading selected validation threshold...")

    with open(THRESHOLD_PATH, "r") as file:
        threshold_data = json.load(file)

    threshold = threshold_data["best_result"]["threshold"]

    print("Selected threshold:", threshold)

    print("\nLoading official NSL-KDD test data...")

    _, _, X_test, y_test = load_data()

    print("Test records:", len(y_test))

    with torch.no_grad():
        logits = model(X_test)
        probabilities = torch.sigmoid(logits).numpy()

    truth = y_test.int().numpy()

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "model": "Federated MLP (FedAvg)",
        "dataset": "NSL-KDD",
        "evaluation_data": "Official KDDTest+",
        "threshold": float(threshold),
        "test_records": len(y_test),
        "accuracy": float(
            accuracy_score(truth, predictions)
        ),
        "precision": float(
            precision_score(truth, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(truth, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(truth, predictions, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            truth, predictions
        ).tolist(),
    }

    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(RESULTS_PATH, "w") as file:
        json.dump(metrics, file, indent=2)

    print("\n========== OFFICIAL TEST RESULTS ==========")
    print("Threshold:", threshold)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")

    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print("\nResults saved to:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()
