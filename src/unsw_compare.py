
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CENTRALIZED_FILE = RESULTS_DIR / "unsw_centralized_metrics.json"
FEDERATED_FILE = RESULTS_DIR / "unsw_federated_metrics.json"


def load_results(file_path):
    with open(file_path, "r") as file:
        return json.load(file)


def main():
    centralized = load_results(CENTRALIZED_FILE)
    federated = load_results(FEDERATED_FILE)

    metrics = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1_score"),
    ]

    print("\n========== UNSW-NB15 MODEL COMPARISON ==========")

    print(
        f"\n{'Metric':<15}"
        f"{'Centralized':>15}"
        f"{'Federated':>15}"
        f"{'Difference':>15}"
    )

    print("-" * 60)

    for label, key in metrics:
        central_value = centralized[key] * 100
        federated_value = federated[key] * 100
        difference = federated_value - central_value

        print(
            f"{label:<15}"
            f"{central_value:>14.2f}%"
            f"{federated_value:>14.2f}%"
            f"{difference:>+14.2f}%"
        )

    print("\n========== CONFUSION MATRICES ==========")

    print("\nCentralized MLP:")
    for row in centralized["confusion_matrix"]:
        print(row)

    print("\nFederated MLP (FedAvg):")
    for row in federated["confusion_matrix"]:
        print(row)

    comparison = {
        "dataset": "UNSW-NB15",
        "centralized": centralized,
        "federated": federated,
        "federated_minus_centralized": {
            key: round(federated[key] - centralized[key], 6)
            for _, key in metrics
        },
    }

    output_file = RESULTS_DIR / "unsw_model_comparison.json"

    with open(output_file, "w") as file:
        json.dump(comparison, file, indent=4)

    print("\nComparison saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
