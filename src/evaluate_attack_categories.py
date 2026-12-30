
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import IDSNet
from train_mlp import load_data

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "federated_iid.pt"

COLUMNS = [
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
    "dst_host_srv_rerror_rate", "label", "difficulty"
]


def main():
    print("Loading official NSL-KDD test data...")

    raw_test = pd.read_csv(
        RAW / "KDDTest+.txt",
        header=None,
        names=COLUMNS,
    )

    raw_test["label"] = (
        raw_test["label"].astype(str).str.strip()
    )

    _, _, X_test, y_test = load_data()

    if len(raw_test) != len(y_test):
        raise ValueError(
            "Raw test records and processed test records do not match."
        )

    print("Loading federated model...")

    model = IDSNet(input_features=X_test.shape[1])

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        logits = model(X_test)
        predictions = (logits > 0).int().numpy()

    raw_test["prediction"] = predictions

    train = pd.read_csv(
        RAW / "KDDTrain+.txt",
        header=None,
        names=COLUMNS,
        usecols=[41],
    )

    train_labels = set(
        train.iloc[:, 0].astype(str).str.strip()
    )

    raw_test["attack_type"] = raw_test["label"]

    raw_test["category"] = raw_test["label"].apply(
        lambda label:
        "Normal" if label == "normal"
        else "Seen attack" if label in train_labels
        else "Unseen attack"
    )

    print("\n========== OVERALL ATTACK DETECTION ==========")

    for category in ["Seen attack", "Unseen attack"]:
        subset = raw_test[
            raw_test["category"] == category
        ]

        if len(subset) == 0:
            continue

        detected = int(subset["prediction"].sum())
        missed = len(subset) - detected
        recall = detected / len(subset)

        print(f"\n{category}")
        print("Total records:", len(subset))
        print("Detected:", detected)
        print("Missed:", missed)
        print(f"Detection rate: {recall:.4%}")

    print("\n========== INDIVIDUAL ATTACK DETECTION ==========")
    print(
        f"{'Attack':<20}"
        f"{'Total':>10}"
        f"{'Detected':>12}"
        f"{'Missed':>10}"
        f"{'Detection %':>14}"
    )

    attacks = raw_test[
        raw_test["label"] != "normal"
    ]

    for attack, group in attacks.groupby("label"):
        total = len(group)
        detected = int(group["prediction"].sum())
        missed = total - detected
        rate = 100 * detected / total

        print(
            f"{attack:<20}"
            f"{total:>10}"
            f"{detected:>12}"
            f"{missed:>10}"
            f"{rate:>13.2f}%"
        )

    print("\nDiagnostic completed.")
    print("Threshold used: 0.50 (original model threshold)")


if __name__ == "__main__":
    main()
