"""Train real multi-class intrusion detection MLPs on NSL-KDD, CIC-IDS2017, and UNSW-NB15."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
OUT_MODELS = ROOT / "models" / "multi_threat"
OUT_RESULTS = ROOT / "results" / "multi_threat"

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

NSL_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS", "processtable": "DoS",
    "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


class MultiClassIDSNet(nn.Module):
    def __init__(self, input_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    """Compute multi-class accuracy, macro/weighted scores, confusion matrix, and OvR FPR."""
    num_classes = len(class_names)
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )

    per_class = {}
    fpr_values = []
    total = int(cm.sum())
    for idx, cls in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        neg = fp + tn
        fpr = float(fp / neg) if neg > 0 else 0.0
        fpr_values.append(fpr)
        per_class[cls] = {
            "precision": float(report[cls]["precision"]),
            "recall": float(report[cls]["recall"]),
            "f1_score": float(report[cls]["f1-score"]),
            "fpr": fpr,
            "support": int(report[cls]["support"]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_fpr": float(np.mean(fpr_values)) if fpr_values else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _train_and_save(
    key: str,
    display_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    preprocessor,
    raw_samples: list[dict],
    epochs: int = 12,
    batch_size: int = 512,
):
    torch.manual_seed(42)
    num_classes = len(class_names)
    model = MultiClassIDSNet(X_train.shape[1], num_classes)

    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (num_classes * np.maximum(counts, 1.0)), 0.0)
    weights = np.clip(weights, 0.25, 10.0)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_test), 4096):
            logits = model(torch.from_numpy(X_test[start : start + 4096]))
            preds.extend(logits.argmax(dim=1).numpy().tolist())
    y_pred = np.asarray(preds, dtype=np.int64)
    computed = compute_multiclass_metrics(y_test, y_pred, class_names)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_features": int(X_train.shape[1]),
            "num_classes": int(num_classes),
            "class_names": class_names,
        },
        OUT_MODELS / f"{key}_multiclass.pt",
    )
    if preprocessor is not None:
        joblib.dump(preprocessor, OUT_MODELS / f"{key}_multiclass_preprocessor.joblib")

    metrics = {
        "dataset": key,
        "dataset_display": display_name,
        "source": "real_public_dataset",
        "metrics_source": "checkpoint_inference",
        "num_classes": num_classes,
        "class_names": class_names,
        "input_features": int(X_train.shape[1]),
        "train_records": int(len(y_train)),
        "test_records": int(len(y_test)),
        **computed,
    }
    (OUT_RESULTS / f"{key}_multiclass_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[{display_name}] acc={computed['accuracy']:.4f} macro_f1={computed['macro_f1']:.4f} "
        f"macro_recall={computed['macro_recall']:.4f} macro_fpr={computed['macro_fpr']:.4f} "
        f"weighted_f1={computed['weighted_f1']:.4f} classes={class_names}"
    )
    return metrics, raw_samples


def train_nslkdd():
    train_df = pd.read_csv(ROOT / "data" / "raw" / "KDDTrain+.txt", header=None, names=NSL_COLUMNS)
    test_df = pd.read_csv(ROOT / "data" / "raw" / "KDDTest+.txt", header=None, names=NSL_COLUMNS)
    for df in (train_df, test_df):
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df["family"] = df["label"].map(lambda l: NSL_MAP.get(l, "DoS"))

    class_names = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    c2i = {c: i for i, c in enumerate(class_names)}
    y_train = train_df["family"].map(c2i).to_numpy(dtype=np.int64)
    y_test = test_df["family"].map(c2i).to_numpy(dtype=np.int64)

    drop_cols = ["label", "difficulty", "family"]
    X_train_raw = train_df.drop(columns=drop_cols)
    X_test_raw = test_df.drop(columns=drop_cols)
    cat_cols = ["protocol_type", "service", "flag"]
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        sparse_threshold=0,
    )
    X_train = pre.fit_transform(X_train_raw).astype(np.float32)
    X_test = pre.transform(X_test_raw).astype(np.float32)

    samples = []
    for cls in class_names:
        sub = test_df[test_df["family"] == cls]
        if len(sub) > 0:
            row = sub.iloc[0]
            samples.append(
                {
                    "dataset": "nslkdd",
                    "true_class": cls,
                    "raw_label": str(row["label"]),
                    "features": {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in X_test_raw.columns},
                }
            )
    return _train_and_save("nslkdd", "NSL-KDD", X_train, y_train, X_test, y_test, class_names, pre, samples, epochs=12)


def train_unsw():
    raw_dir = ROOT.parent / "data" / "unsw_nb15" / "raw"
    train_df = pd.read_csv(raw_dir / "UNSW_NB15_training-set.csv")
    test_df = pd.read_csv(raw_dir / "UNSW_NB15_testing-set.csv")
    for df in (train_df, test_df):
        df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()

    class_names = sorted(train_df["attack_cat"].unique().tolist())
    c2i = {c: i for i, c in enumerate(class_names)}
    y_train = train_df["attack_cat"].map(c2i).to_numpy(dtype=np.int64)
    y_test = test_df["attack_cat"].map(lambda c: c2i.get(c, 0)).to_numpy(dtype=np.int64)

    drop_cols = [c for c in ["id", "label", "attack_cat"] if c in train_df.columns]
    X_train_raw = train_df.drop(columns=drop_cols)
    X_test_raw = test_df.drop(columns=drop_cols)
    cat_cols = X_train_raw.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X_train_raw.columns if c not in cat_cols]

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        sparse_threshold=0,
    )
    X_train = pre.fit_transform(X_train_raw).astype(np.float32)
    X_test = pre.transform(X_test_raw).astype(np.float32)

    samples = []
    for cls in class_names:
        sub = test_df[test_df["attack_cat"] == cls]
        if len(sub) > 0:
            row = sub.iloc[0]
            samples.append(
                {
                    "dataset": "unsw_nb15",
                    "true_class": cls,
                    "raw_label": cls,
                    "features": {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in X_test_raw.columns},
                }
            )
    return _train_and_save("unsw_nb15", "UNSW-NB15", X_train, y_train, X_test, y_test, class_names, pre, samples, epochs=10)


def _cic_family(label: str) -> str:
    l = str(label).strip().lower()
    if l == "benign":
        return "Benign"
    if "ddos" in l:
        return "DDoS"
    if "dos" in l:
        return "DoS"
    if "portscan" in l:
        return "PortScan"
    if "bot" in l:
        return "Botnet"
    return "Infiltration_Other"


def train_cic():
    csv_path = ROOT / "data" / "cicids2017" / "interim" / "cicids2017_sampled_v1.csv"
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["family"] = df["Label"].map(_cic_family)

    # Cap at 120k stratified rows for fast reproducible CPU training while preserving rare classes
    sampled_parts = []
    rng = np.random.default_rng(42)
    for fam, grp in df.groupby("family"):
        cap = min(len(grp), 30000)
        sampled_parts.append(grp.sample(n=cap, random_state=42))
    df = pd.concat(sampled_parts, ignore_index=True)

    feature_cols = [c for c in df.columns if c not in ("Label", "family")]
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0.0)
    # Clip extreme values to keep StandardScaler numerically stable
    X_df = X_df.clip(lower=-1e9, upper=1e9)

    class_names = sorted(df["family"].unique().tolist())
    c2i = {c: i for i, c in enumerate(class_names)}
    y_all = df["family"].map(c2i).to_numpy(dtype=np.int64)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_df, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    samples = []
    for cls in class_names:
        idxs = np.where(y_test == c2i[cls])[0]
        if len(idxs) > 0:
            row = X_test_raw.iloc[idxs[0]]
            samples.append(
                {
                    "dataset": "cicids2017",
                    "true_class": cls,
                    "raw_label": cls,
                    "features": {c: float(row[c]) for c in feature_cols},
                }
            )
    return _train_and_save(
        "cicids2017",
        "CIC-IDS2017",
        X_train,
        y_train,
        X_test,
        y_test,
        class_names,
        {"scaler": scaler, "feature_cols": feature_cols},
        samples,
        epochs=10,
    )


def main():
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    all_samples = []
    summary = {}
    for fn in (train_nslkdd, train_unsw, train_cic):
        metrics, samples = fn()
        summary[metrics["dataset"]] = metrics
        all_samples.extend(samples)

    (OUT_RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_RESULTS / "sample_records.json").write_text(json.dumps(all_samples, indent=2), encoding="utf-8")
    print("Multi-class IDS training complete. Saved to", OUT_RESULTS)


if __name__ == "__main__":
    main()
