
from pathlib import Path
from collections import Counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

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


def load_file(filename):
    df = pd.read_csv(
        RAW / filename,
        header=None,
        names=COLUMNS,
    )

    for column in CATEGORICAL + ["label"]:
        df[column] = df[column].astype(str).str.strip()

    return df


def main():
    print("Loading original NSL-KDD files...")

    train = load_file("KDDTrain+.txt")
    test = load_file("KDDTest+.txt")

    train_attacks = set(
        train.loc[train["label"] != "normal", "label"]
    )
    test_attacks = set(
        test.loc[test["label"] != "normal", "label"]
    )

    unseen_attacks = sorted(test_attacks - train_attacks)

    print("\n========== ATTACK CATEGORY SUMMARY ==========")
    print("Attack categories in training:", len(train_attacks))
    print("Attack categories in test:", len(test_attacks))
    print("Attack categories unseen during training:", len(unseen_attacks))

    print("\nUnseen attack categories:")
    for attack in unseen_attacks:
        count = int((test["label"] == attack).sum())
        print(f"{attack}: {count} records")

    print("\n========== CATEGORICAL FEATURE DIFFERENCES ==========")

    for column in CATEGORICAL:
        train_values = set(train[column].unique())
        test_values = set(test[column].unique())

        unseen_values = sorted(test_values - train_values)

        unseen_rows = int(
            test[column].isin(unseen_values).sum()
        )

        print(f"\nFeature: {column}")
        print("Training unique values:", len(train_values))
        print("Test unique values:", len(test_values))
        print("Unseen test values:", unseen_values)
        print("Test rows containing unseen values:", unseen_rows)

    print("\n========== ATTACK CATEGORY COUNTS IN TEST ==========")

    print(
        test.loc[test["label"] != "normal", "label"]
        .value_counts()
        .to_string()
    )

    print("\nInvestigation completed.")


if __name__ == "__main__":
    main()
