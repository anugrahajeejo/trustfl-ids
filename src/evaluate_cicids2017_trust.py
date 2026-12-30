
import argparse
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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["honest", "poison"],
        required=True,
    )

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid"],
        required=True,
    )

    args = parser.parse_args()

    experiment = args.experiment
    partition = args.partition

    model_path = (
        ROOT / "models" / "cicids2017" /
        f"trust_{experiment}_{partition}.pt"
    )

    test_path = (
        ROOT / "data" / "cicids2017" / "processed" /
        "test.npz"
    )

    output_path = (
        ROOT / "results" / "cicids2017" /
        f"trust_{experiment}_{partition}_metrics.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    if output_path.exists():
        raise FileExistsError(
            f"Metrics file already exists: {output_path}"
        )

    print(
        f"Evaluating CIC-IDS2017 "
        f"{experiment.upper()} {partition.upper()} trust model..."
    )

    with np.load(test_path) as data:

        X_test = data["X"].astype(np.float32)
        y_test = data["y"].astype(np.int64)

    model = create_model()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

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

            predictions.extend(
                batch_predictions.tolist()
            )

    y_pred = np.asarray(
        predictions,
        dtype=np.int64,
    )

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\n========== TRUST MODEL EVALUATION ==========")

    print(f"Experiment   : {experiment}")
    print(f"Partition    : {partition}")
    print(f"Test records : {len(y_test)}")
    print(f"Features     : {X_test.shape[1]}")
    print(f"Accuracy     : {accuracy:.4f}")
    print(f"Precision    : {precision:.4f}")
    print(f"Recall       : {recall:.4f}")
    print(f"F1-score     : {f1:.4f}")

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
        "method": "Reputation-Based Trust Aggregation",
        "experiment": experiment,
        "partition": partition,
        "test_records": int(len(y_test)),
        "features": int(X_test.shape[1]),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
