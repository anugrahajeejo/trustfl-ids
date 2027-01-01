
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from model import IDSNet
from train_mlp import load_data

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RAW_DIR = ROOT / "data" / "raw"

THRESHOLD = 0.5


def normalize_categories(path):
    values = pd.read_csv(
        path,
        header=None,
        usecols=[41]
    )[41]

    return (
        values.astype(str)
        .str.strip()
        .str.rstrip(".")
        .to_numpy()
    )


def get_predictions(model_name, X_test):
    model_path = MODELS / f"federated_{model_name}.pt"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        X_tensor = torch.as_tensor(
            X_test,
            dtype=torch.float32
        )

        logits = model(X_tensor).reshape(-1)
        probabilities = torch.sigmoid(logits).numpy()

    return (probabilities >= THRESHOLD).astype(int)


def main():
    print("Loading NSL-KDD test data...")

    _, _, X_test, y_test = load_data()

    test_categories = normalize_categories(
        RAW_DIR / "KDDTest+.txt"
    )

    train_categories = normalize_categories(
        RAW_DIR / "KDDTrain+.txt"
    )

    actual = np.asarray(y_test).reshape(-1).astype(int)

    if len(actual) != len(test_categories):
        raise ValueError("Test category count mismatch.")

    iid_predictions = get_predictions("iid", X_test)
    non_iid_predictions = get_predictions("non_iid", X_test)

    known_categories = set(train_categories)

    is_normal = test_categories == "normal"
    is_attack = ~is_normal

    is_unseen = ~np.isin(
        test_categories,
        list(known_categories)
    )

    groups = {
        "Normal traffic": is_normal,
        "Seen attacks": is_attack & ~is_unseen,
        "Unseen attacks": is_attack & is_unseen,
        "All attacks": is_attack,
    }

    print("\n========== IID vs NON-IID GROUP COMPARISON ==========")
    print(
        f"{'Group':20} {'Records':>9} "
        f"{'IID %':>12} {'Non-IID %':>12}"
    )

    for name, mask in groups.items():
        count = int(mask.sum())

        if count == 0:
            continue

        iid_rate = 100 * np.mean(iid_predictions[mask] == 1)
        non_iid_rate = 100 * np.mean(non_iid_predictions[mask] == 1)

        print(
            f"{name:20} {count:9} "
            f"{iid_rate:11.2f}% {non_iid_rate:11.2f}%"
        )

    print("\n========== PER-ATTACK CATEGORY COMPARISON ==========")
    print(
        f"{'Category':18} {'Type':8} {'Records':>8} "
        f"{'IID %':>10} {'Non-IID %':>12} {'Change':>10}"
    )

    category_rows = []

    for category in sorted(set(test_categories) - {"normal"}):
        mask = test_categories == category
        count = int(mask.sum())

        iid_rate = 100 * np.mean(iid_predictions[mask] == 1)
        non_iid_rate = 100 * np.mean(non_iid_predictions[mask] == 1)

        status = (
            "UNSEEN"
            if category not in known_categories
            else "SEEN"
        )

        change = non_iid_rate - iid_rate

        category_rows.append({
            "category": category,
            "status": status,
            "records": count,
            "iid_detection_percent": round(iid_rate, 2),
            "non_iid_detection_percent": round(non_iid_rate, 2),
            "change_percentage_points": round(change, 2),
        })

        print(
            f"{category:18} {status:8} {count:8} "
            f"{iid_rate:9.2f}% {non_iid_rate:11.2f}% "
            f"{change:+9.2f}"
        )

    output_path = ROOT / "results" / "iid_non_iid_category_comparison.csv"

    pd.DataFrame(category_rows).to_csv(
        output_path,
        index=False
    )

    print("\nCategory comparison saved to:", output_path)
    print("\nAnalysis completed. No models modified.")


if __name__ == "__main__":
    main()
