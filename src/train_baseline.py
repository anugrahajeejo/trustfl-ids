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
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading processed NSL-KDD data...")
train = np.load(DATA_DIR / "train.npz")
test = np.load(DATA_DIR / "test.npz")

X_train, y_train = train["X"], train["y"]
X_test, y_test = test["X"], test["y"]

print(f"Training records: {len(y_train)}")
print(f"Test records: {len(y_test)}")
print(f"Features: {X_train.shape[1]}")

print("\nTraining baseline Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
)
model.fit(X_train, y_train)

print("Evaluating model...")
predictions = model.predict(X_test)

metrics = {
    "model": "Random Forest",
    "dataset": "NSL-KDD",
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(y_test, predictions, zero_division=0)),
    "recall": float(recall_score(y_test, predictions, zero_division=0)),
    "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    "classification_report": classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    ),
}

joblib.dump(model, MODEL_DIR / "baseline.joblib")

with open(RESULTS_DIR / "baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=2)

print("\n--- BASELINE RESULTS ---")
print(f"Accuracy:  {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall:    {metrics['recall']:.4f}")
print(f"F1-score:  {metrics['f1_score']:.4f}")
print("\nConfusion matrix:")
print(np.array(metrics["confusion_matrix"]))
print("\nSaved model to models/baseline.joblib")
print("Saved metrics to results/baseline_metrics.json")
