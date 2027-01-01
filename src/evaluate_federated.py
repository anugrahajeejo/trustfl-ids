
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import IDSNet
from train_mlp import load_data, evaluate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid"],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    partition = args.partition
    seed = args.seed

    model_path = (
        ROOT / "models" /
        f"federated_{partition}_seed_{seed}.pt"
    )

    results_path = (
        ROOT / "results" /
        f"federated_{partition}_seed_{seed}_metrics.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    _, _, X_test, y_test = load_data()

    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)

    metrics = {
        "model": f"Federated MLP (FedAvg, {partition})",
        "dataset": "NSL-KDD",
        "partition": partition,
        "seed": seed,
        "num_clients": 3,
        "num_rounds": 20,
        "local_epochs": 1,
        "learning_rate": 0.001,
        "dp_enabled": False,
        "test_records": len(y_test),
        **evaluate(model, X_test, y_test),
    }

    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"\n--- FEDERATED {partition.upper()} "
        f"SEED {seed} RESULTS ---"
    )

    print(f"Test records: {metrics['test_records']}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")

    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print(f"\nSaved metrics to {results_path}")


if __name__ == "__main__":
    main()
