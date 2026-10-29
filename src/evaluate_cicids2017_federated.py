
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

ROOT = Path(__file__).resolve().parent.parent

# Load the Non-IID federated model
MODEL_PATH = ROOT / "models" / "cicids2017" / "fedavg_non_iid.pt"

TEST_PATH = ROOT / "data" / "cicids2017" / "processed" / "test.npz"

# Save Non-IID results separately
OUTPUT_PATH = ROOT / "results" / "cicids2017" / "fedavg_non_iid_metrics.json"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_PATH}")

    # Load test dataset
    data = np.load(TEST_PATH)
    X_test = data["X"].astype(np.float32)
    y_test = data["y"].astype(np.int64)

    # Load trained global model
    model = create_model()
    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Generate predictions in batches to avoid excessive memory use
    predictions = []
    batch_size = 4096

    with torch.no_grad():
        for start in range(0, len(X_test), batch_size):
            X_batch = torch.from_numpy(
                X_test[start:start + batch_size]
            )
            logits = model(X_batch)
            probabilities = torch.sigmoid(logits)
            batch_predictions = (
                probabilities >= 0.5
            ).int().numpy()

            predictions.extend(batch_predictions.tolist())

    y_pred = np.asarray(predictions, dtype=np.int64)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n===== CIC-IDS2017 Non-IID FedAvg Evaluation =====")
    print(f"Test records: {len(y_test):,}")
    print(f"Features: {X_test.shape[1]}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(cm)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Benign", "Attack"],
            zero_division=0,
        )
    )

    # Save results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": "CIC-IDS2017",
        "method": "FedAvg",
        "partition": "non_iid",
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