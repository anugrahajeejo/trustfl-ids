
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from unsw_fl_common import create_model, load_test_data


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "unsw_federated_iid.pt"
RESULTS_DIR = ROOT / "results"


def main():
    print("Loading UNSW-NB15 testing data...")

    X_test, y_test = load_test_data()

    print("Testing records:", len(y_test))
    print("Input features:", X_test.shape[1])

    print("\nLoading federated global model...")

    model = create_model()
    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)

    print("Global model loaded successfully!")

    print("\nEvaluating model...")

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

    print("\n========== UNSW-NB15 FEDERATED RESULTS ==========")

    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predictions,
            target_names=["Normal", "Attack"],
            zero_division=0,
        )
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": "UNSW-NB15",
        "model": "Federated MLP with FedAvg",
        "clients": 3,
        "rounds": 20,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    import json

    with open(
        RESULTS_DIR / "unsw_federated_metrics.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation completed!")
    print(
        "Results saved to "
        "results/unsw_federated_metrics.json"
    )


if __name__ == "__main__":
    main()
