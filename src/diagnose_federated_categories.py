
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import confusion_matrix

from model import IDSNet
from train_mlp import load_data

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "federated_iid.pt"
RAW_DIR = ROOT / "data" / "raw"

def normalize_categories(path):
    values = pd.read_csv(
        path,
        header=None,
        usecols=[41]
    )[41]

    return values.astype(str).str.strip().str.rstrip(".").to_numpy()


def main():
    print("Loading NSL-KDD data...")

    _, _, X_test, y_test = load_data()

    train_categories = normalize_categories(
        RAW_DIR / "KDDTrain+.txt"
    )

    test_categories = normalize_categories(
        RAW_DIR / "KDDTest+.txt"
    )

    if len(test_categories) != len(y_test):
        raise ValueError("Test category count does not match test labels.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    print("Generating predictions...")

    with torch.no_grad():
        X_tensor = torch.as_tensor(
            X_test,
            dtype=torch.float32
        )

        logits = model(X_tensor).reshape(-1)
        probabilities = torch.sigmoid(logits).numpy()

    predictions = (probabilities >= 0.5).astype(int)
    actual = np.asarray(y_test).reshape(-1).astype(int)

    if len(predictions) != len(test_categories):
        raise ValueError("Prediction count does not match test categories.")

    known_categories = set(train_categories)

    is_normal = test_categories == "normal"
    is_unseen = ~np.isin(test_categories, list(known_categories))
    is_attack = ~is_normal

    seen_attack = is_attack & ~is_unseen
    unseen_attack = is_attack & is_unseen

    print("\n========== DATA DISTRIBUTION ==========")
    print("Total test records:", len(actual))
    print("Normal records:", int(is_normal.sum()))
    print("Seen attack records:", int(seen_attack.sum()))
    print("Unseen attack records:", int(unseen_attack.sum()))

    print("\n========== ATTACK DETECTION ==========")

    def report_group(name, mask):
        count = int(mask.sum())

        if count == 0:
            print(name, ": No records")
            return

        detected = int((predictions[mask] == 1).sum())
        missed = count - detected
        recall = detected / count

        print(f"\n{name}")
        print("Records:", count)
        print("Detected attacks:", detected)
        print("Missed attacks:", missed)
        print(f"Attack detection rate: {recall:.4f} ({recall * 100:.2f}%)")

    report_group("SEEN ATTACKS", seen_attack)
    report_group("UNSEEN ATTACKS", unseen_attack)

    print("\n========== NORMAL TRAFFIC ==========")

    normal_count = int(is_normal.sum())
    false_alarms = int((predictions[is_normal] == 1).sum())

    print("Normal records:", normal_count)
    print("Incorrectly flagged as attacks:", false_alarms)

    if normal_count:
        print(
            "False positive rate:",
            f"{false_alarms / normal_count:.4f}"
        )

    print("\n========== PER-ATTACK CATEGORY ==========")

    for category in sorted(set(test_categories) - {"normal"}):
        mask = test_categories == category
        count = int(mask.sum())
        detected = int((predictions[mask] == 1).sum())
        missed = count - detected

        status = (
            "UNSEEN"
            if category not in known_categories
            else "SEEN"
        )

        print(
            f"{category:18} | {status:6} | "
            f"Records: {count:5} | "
            f"Detected: {detected:5} | "
            f"Missed: {missed:5} | "
            f"Detection rate: {detected / count * 100:6.2f}%"
        )

    print("\n========== OVERALL CONFUSION MATRIX ==========")
    print(confusion_matrix(actual, predictions, labels=[0, 1]))

    print("\nDiagnostic completed. Original model and metrics unchanged.")


if __name__ == "__main__":
    main()
