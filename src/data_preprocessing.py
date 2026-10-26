from pathlib import Path
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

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

CATEGORICAL = ["protocol_type", "service", "flag"]

def load_dataset(filename):
    path = RAW / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["label"] = df["label"].astype(str).str.strip()
    return df

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    train = load_dataset("KDDTrain+.txt")
    test = load_dataset("KDDTest+.txt")

    # 0 = normal, 1 = any attack
    y_train = (train["label"] != "normal").astype("int8")
    y_test = (test["label"] != "normal").astype("int8")

    # Exclude label and difficulty from the model features.
    X_train = train.drop(columns=["label", "difficulty"])
    X_test = test.drop(columns=["label", "difficulty"])

    numeric = [
        column for column in X_train.columns
        if column not in CATEGORICAL
    ]

    # Fit the encoder on training data only.
    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL,
        ),
        ("numeric", "passthrough", numeric),
    ])

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    # Save features and labels separately.
    import numpy as np

    np.savez_compressed(
        PROCESSED / "train.npz",
        X=X_train_ready.toarray().astype("float32")
        if hasattr(X_train_ready, "toarray")
        else X_train_ready.astype("float32"),
        y=y_train.to_numpy(),
    )

    np.savez_compressed(
        PROCESSED / "test.npz",
        X=X_test_ready.toarray().astype("float32")
        if hasattr(X_test_ready, "toarray")
        else X_test_ready.astype("float32"),
        y=y_test.to_numpy(),
    )

    # Keep preprocessing for consistent future use.
    import joblib
    joblib.dump(preprocessor, ROOT / "models" / "preprocessor.joblib")

    summary = {
        "train_records": int(len(y_train)),
        "test_records": int(len(y_test)),
        "input_features_after_encoding": int(X_train_ready.shape[1]),
        "train_normal": int((y_train == 0).sum()),
        "train_attack": int((y_train == 1).sum()),
        "test_normal": int((y_test == 0).sum()),
        "test_attack": int((y_test == 1).sum()),
    }

    with open(RESULTS / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Preprocessing completed successfully!")
    print(json.dumps(summary, indent=2))
    print("Saved processed data in:", PROCESSED)

if __name__ == "__main__":
    main()
