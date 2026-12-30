
import argparse
import json
from pathlib import Path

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

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["honest", "poison"],
        required=True,
    )

    args = parser.parse_args()

    model_path = (
        MODELS_DIR / f"unsw_trust_{args.experiment}_iid.pt"
    )

    results_path = (
        RESULTS_DIR / f"unsw_trust_{args.experiment}_iid_metrics.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if results_path.exists():
        raise FileExistsError(
            f"Will not overwrite existing results: {results_path}"
        )

    print("Loading UNSW-NB15 testing data...")

    X_test, y_test = load_test_data()

    print("Testing records:", len(y_test))
    print("Input features:", X_test.shape[1])

    print("\nLoading reputation-based model...")

    model = create_model()

    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    print("Model loaded successfully!")

    print("\nEvaluating model...")

    model.eval()

    with torch.no_grad():
        logits = model(X_test)

    predictions = (logits > 0).int().numpy()
    actual = y_test.int().numpy()

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0,
    )

    cm = confusion_matrix(actual, predictions)

    print(
        f"\n========== UNSW TRUST {args.experiment.upper()} RESULTS =========="
    )

    print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1-score:  {f1:.4f} ({f1 * 100:.2f}%)")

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

    results = {
        "dataset": "UNSW-NB15",
        "model": "Reputation-based Federated MLP",
        "experiment": args.experiment,
        "clients": 3,
        "rounds": 10,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation completed!")
    print("Results saved to:", results_path)


if __name__ == "__main__":
    main()
