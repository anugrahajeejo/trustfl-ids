
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "cicids2017" / "processed"
MODEL_DIR = ROOT / "models" / "cicids2017"
RESULTS_DIR = ROOT / "results" / "cicids2017"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading processed CIC-IDS2017 data...")

train = np.load(DATA_DIR / "train.npz")
test = np.load(DATA_DIR / "test.npz")

X_train = train["X"].astype(np.float32)
y_train = train["y"].astype(np.int64).reshape(-1)

X_test = test["X"].astype(np.float32)
y_test = test["y"].astype(np.int64).reshape(-1)

print(f"Training records: {len(y_train):,}")
print(f"Test records: {len(y_test):,}")
print(f"Features: {X_train.shape[1]}")

print("\nTraining centralized Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)

model.fit(X_train, y_train)

print("\nEvaluating model...")

predictions = model.predict(X_test)

metrics = {
    "model": "Random Forest",
    "dataset": "CIC-IDS2017",
    "training_records": int(len(y_train)),
    "test_records": int(len(y_test)),
    "features": int(X_train.shape[1]),
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision": float(
        precision_score(
            y_test, predictions, zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_test, predictions, zero_division=0
        )
    ),
    "f1_score": float(
        f1_score(
            y_test, predictions, zero_division=0
        )
    ),
    "confusion_matrix": confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).tolist(),
    "classification_report": classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Benign", "Attack"],
        output_dict=True,
        zero_division=0,
    ),
}

model_path = MODEL_DIR / "centralized_random_forest.joblib"
metrics_path = RESULTS_DIR / "centralized_baseline_metrics.json"

joblib.dump(model, model_path)

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

print("\n--- CIC-IDS2017 CENTRALIZED BASELINE ---")
print(f"Accuracy:  {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall:    {metrics['recall']:.4f}")
print(f"F1-score:  {metrics['f1_score']:.4f}")

print("\nConfusion matrix:")
print(np.array(metrics["confusion_matrix"]))

print(f"\nModel saved to: {model_path}")
print(f"Metrics saved to: {metrics_path}")
