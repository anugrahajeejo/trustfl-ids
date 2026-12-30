"""Live inference wrapper for multi-class IDS, phishing URL, and malware detectors."""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
MULTI_DIR = SRC_DIR / "multi_threat"
MODELS_MT = ROOT / "models" / "multi_threat"

for p in (str(SRC_DIR), str(MULTI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from malware_detector import predict_malware  # noqa: E402
from phishing_detector import predict_url  # noqa: E402
from train_multiclass_ids import MultiClassIDSNet  # noqa: E402

_ids_cache: dict[str, dict] = {}


def _load_ids_model(dataset: str) -> dict:
    if dataset in _ids_cache:
        return _ids_cache[dataset]
    model_path = MODELS_MT / f"{dataset}_multiclass.pt"
    pre_path = MODELS_MT / f"{dataset}_multiclass_preprocessor.joblib"
    if not model_path.exists() or not pre_path.exists():
        raise FileNotFoundError(
            f"Multi-class model for '{dataset}' not found. Run src/multi_threat/train_multiclass_ids.py first."
        )
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    model = MultiClassIDSNet(ckpt["input_features"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pre = joblib.load(pre_path)
    bundle = {
        "model": model,
        "preprocessor": pre,
        "class_names": ckpt["class_names"],
    }
    _ids_cache[dataset] = bundle
    return bundle


def predict_intrusion(dataset: str, features: dict) -> dict:
    bundle = _load_ids_model(dataset)
    pre = bundle["preprocessor"]

    if dataset == "cicids2017":
        cols = pre["feature_cols"]
        row = [[float(features.get(c, 0.0)) for c in cols]]
        arr = np.asarray(row, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e9, neginf=-1e9)
        arr = np.clip(arr, -1e9, 1e9)
        X = pre["scaler"].transform(arr).astype(np.float32)
    else:
        df = pd.DataFrame([features])
        X = pre.transform(df).astype(np.float32)

    with torch.no_grad():
        logits = bundle["model"](torch.from_numpy(X))
        probs = torch.softmax(logits, dim=1)[0].numpy()

    idx = int(np.argmax(probs))
    pred_class = bundle["class_names"][idx]
    confidence = float(probs[idx])
    is_attack = pred_class.lower() not in ("normal", "benign")

    if not is_attack:
        severity = "info"
    elif pred_class.lower() in ("u2r", "r2l", "backdoor", "shellcode", "worms", "botnet", "infiltration_other"):
        severity = "critical"
    elif confidence >= 0.75:
        severity = "critical"
    else:
        severity = "warning"

    top_probs = sorted(
        [
            {"class_name": name, "probability": round(float(p), 4)}
            for name, p in zip(bundle["class_names"], probs)
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )[:5]

    return {
        "threat_type": "intrusion",
        "dataset": dataset,
        "verdict": pred_class,
        "is_threat": is_attack,
        "confidence": round(confidence, 4),
        "risk_score": round(1.0 - float(probs[0]) if bundle["class_names"][0].lower() in ("normal", "benign") else confidence if is_attack else 1.0 - confidence, 4),
        "severity": severity,
        "top_probabilities": top_probs,
        "model_source": "real_public_dataset",
    }


__all__ = ["predict_intrusion", "predict_url", "predict_malware"]
