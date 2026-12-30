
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
    classification_report,
)

from cicids2017_fl_common import create_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "cicids2017" /
    "poison_fedavg_iid.pt"
)

TEST_PATH = (
    ROOT / "data" / "cicids2017" /
    "processed" / "test.npz"
)

OUTPUT_PATH = (
    ROOT / "results" / "cicids2017" /
    "poison_fedavg_iid_metrics.json"
)


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Will not overwrite: {OUTPUT_PATH}"
        )

    print("Evaluating poisoned standard FedAvg model...")

    with np.load(TEST_PATH) as data:
        X_test = data["X"].astype(np.float32)
        y_test = data["y"].astype(np.int64)

    model = create_model()

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X_test), 4096):

            X_batch = torch.from_numpy(
                X_test[start:start + 4096]
            )

            logits = model(X_batch)

            probabilities = torch.sigmoid(logits)

            batch_predictions = (
                probabilities >= 0.5
            ).int().numpy()

            predictions.extend(
                batch_predictions.tolist()
            )

    y_pred = np.asarray(predictions, dtype=np.int64)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\n========== POISONED FEDAVG RESULTS ==========")

    print(f"Test records: {len(y_test)}")
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Precision   : {precision:.4f}")
    print(f"Recall      : {recall:.4f}")
    print(f"F1-score    : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0,
        )
    )

    results = {
        "dataset": "CIC-IDS2017 recovered CSV sample",
        "experiment": "poison_fedavg",
        "method": "Standard FedAvg with one label-poisoning client",
        "partition": "iid",
        "num_clients": 3,
        "malicious_client": 2,
        "test_records": int(len(y_test)),
        "features": int(X_test.shape[1]),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    OUTPUT_PATH.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print(f"\nMetrics saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
