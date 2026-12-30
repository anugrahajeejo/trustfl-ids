
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from model import IDSNet
from train_mlp import load_data


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "federated_trust_poison.pt"


def main():
    print("Starting trust-based model evaluation...")

    # Check whether the trained model exists
    if not MODEL_PATH.exists():
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        return

    # Load test data
    _, _, X_test, y_test = load_data()

    print("Test data loaded successfully.")
    print(f"Loading model from: {MODEL_PATH}")

    # Load trained model
    model = IDSNet()

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("Model loaded successfully. Making predictions...")

    # Generate predictions
    with torch.no_grad():
        logits = model(X_test)
        predictions = (logits >= 0).int().cpu().numpy().reshape(-1)

    y_true = y_test.cpu().numpy().astype(int).reshape(-1)
    y_pred = predictions.astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred)

    # Display results
    print("\n==========================================")
    print(" TRUST-BASED FEDERATED MODEL RESULTS")
    print("==========================================")
    print(f"Test records: {len(y_true)}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"F1-score:     {f1:.4f}")
    print("\nConfusion Matrix:")
    print(matrix)
    print("==========================================")


if __name__ == "__main__":
    main()

