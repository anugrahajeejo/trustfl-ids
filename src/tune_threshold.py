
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
from fl_common import load_validation_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "federated_iid.pt"
RESULTS_PATH = ROOT / "results" / "federated_iid_threshold.json"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Federated model not found: {MODEL_PATH}"
        )

    print("Loading federated model...")
    model = IDSNet()

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()

    print("Loading validation data...")
    X_val, y_val = load_validation_data()

    print("Validation records:", len(y_val))

    # Generate attack probabilities.
    with torch.no_grad():
        logits = model(X_val)
        probabilities = torch.sigmoid(logits).numpy()

    truth = y_val.int().numpy()

    results = []

    print("\nTesting different thresholds...")
    print(
        f"{'Threshold':>10} {'Accuracy':>10} "
        f"{'Precision':>10} {'Recall':>10} {'F1':>10}"
    )

    thresholds = np.round(
        np.arange(0.10, 0.91, 0.05), 2
    )

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(truth, predictions)
        precision = precision_score(
            truth, predictions, zero_division=0
        )
        recall = recall_score(
            truth, predictions, zero_division=0
        )
        f1 = f1_score(
            truth, predictions, zero_division=0
        )

        results.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        })

        print(
            f"{threshold:>10.2f} "
            f"{accuracy:>10.4f} "
            f"{precision:>10.4f} "
            f"{recall:>10.4f} "
            f"{f1:>10.4f}"
        )

    # Select the threshold with the highest F1.
    # If F1 is tied, prefer higher recall.
    best = max(
        results,
        key=lambda item: (
            item["f1_score"],
            item["recall"],
        ),
    )

    best_predictions = (
        probabilities >= best["threshold"]
    ).astype(int)

    best["confusion_matrix"] = confusion_matrix(
        truth, best_predictions
    ).tolist()

    output = {
        "model": "Federated MLP (FedAvg)",
        "dataset": "NSL-KDD",
        "evaluation_data": "Validation set",
        "validation_records": len(y_val),
        "selection_method": "Highest validation F1-score",
        "best_result": best,
        "all_threshold_results": results,
    }

    RESULTS_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(RESULTS_PATH, "w") as file:
        json.dump(output, file, indent=2)

    print("\n========== BEST VALIDATION THRESHOLD ==========")
    print("Threshold:", best["threshold"])
    print(f"Accuracy:  {best['accuracy']:.4f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall:    {best['recall']:.4f}")
    print(f"F1-score:  {best['f1_score']:.4f}")
    print("Confusion matrix:")
    print(np.array(best["confusion_matrix"]))

    print("\nResults saved to:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()
