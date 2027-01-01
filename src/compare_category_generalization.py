
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from model import IDSNet
from train_mlp import load_data

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"


def load_categories(path):
    return (
        pd.read_csv(path, header=None, usecols=[41])[41]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
        .to_numpy()
    )


def get_predictions(model_path, X_test):
    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        X = torch.as_tensor(X_test, dtype=torch.float32)
        probabilities = torch.sigmoid(model(X).reshape(-1)).numpy()

    return (probabilities >= 0.5).astype(int)


def main():
    print("Loading official NSL-KDD test data...")

    _, _, X_test, y_test = load_data()
    actual = np.asarray(y_test).reshape(-1).astype(int)

    train_categories = load_categories(
        RAW_DIR / "KDDTrain+.txt"
    )

    test_categories = load_categories(
        RAW_DIR / "KDDTest+.txt"
    )

    if len(test_categories) != len(actual):
        raise ValueError("Test category and label counts do not match.")

    print("Loading centralized and federated models...")

    centralized = get_predictions(
        MODEL_DIR / "mlp_centralised_fair.pt",
        X_test
    )

    federated = get_predictions(
        MODEL_DIR / "federated_iid.pt",
        X_test
    )

    known = set(train_categories)

    normal = test_categories == "normal"
    attack = ~normal
    unseen = ~np.isin(test_categories, list(known))
    seen = attack & ~unseen

    def detection_rate(predictions, mask):
        return 100 * np.mean(predictions[mask] == 1)

    print("\n========== GROUP COMPARISON ==========")
    print(f"{'Group':22} {'Records':>8} {'Centralized':>13} {'FedAvg':>10}")

    groups = [
        ("Normal (false alarms)", normal),
        ("Seen attacks", seen),
        ("Unseen attacks", unseen),
        ("All attacks", attack),
    ]

    for name, mask in groups:
        if mask.sum() == 0:
            continue

        c = detection_rate(centralized, mask)
        f = detection_rate(federated, mask)

        print(
            f"{name:22} {mask.sum():8d} "
            f"{c:12.2f}% {f:9.2f}%"
        )

    print("\n========== PER-ATTACK COMPARISON ==========")
    print(
        f"{'Category':18} {'Status':8} {'Records':>7} "
        f"{'Central':>10} {'FedAvg':>10}"
    )

    for category in sorted(set(test_categories) - {"normal"}):
        mask = test_categories == category
        status = "Seen" if category in known else "Unseen"

        c = detection_rate(centralized, mask)
        f = detection_rate(federated, mask)

        print(
            f"{category:18} {status:8} {mask.sum():7d} "
            f"{c:9.2f}% {f:9.2f}%"
        )

    print("\nComparison completed. No models or results were modified.")


if __name__ == "__main__":
    main()
