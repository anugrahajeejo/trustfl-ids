
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CICIDS_DIR = ROOT / "data" / "cicids2017"
UNSW_DIR = ROOT / "data" / "unsw_nb1"


def inspect_file(file_path):
    print("\n" + "=" * 75)
    print(f"FILE: {file_path.name}")
    print("=" * 75)

    try:
        if file_path.suffix.lower() == ".parquet":
            df = pd.read_parquet(file_path)
        elif file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path, low_memory=False)
        else:
            return

        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(f"Total missing values: {df.isna().sum().sum():,}")

        # Find likely target/label columns.
        label_columns = [
            col for col in df.columns
            if any(word in col.lower()
                   for word in ["label", "attack_cat", "class", "target"])
        ]

        print("\nPossible label columns:")
        if label_columns:
            for col in label_columns:
                print(f"\n{col}:")
                print(df[col].value_counts(dropna=False).head(20))
        else:
            print("No obvious label column found.")

    except Exception as error:
        print(f"ERROR: {error}")


def main():
    print("CICIDS2017 DATASET INSPECTION")

    if CICIDS_DIR.exists():
        for file_path in sorted(CICIDS_DIR.glob("*.parquet")):
            inspect_file(file_path)
    else:
        print(f"CICIDS2017 folder not found: {CICIDS_DIR}")

    print("\n\nUNSW-NB15 DATASET INSPECTION")

    if UNSW_DIR.exists():
        for file_path in sorted(UNSW_DIR.glob("*.csv")):
            inspect_file(file_path)
    else:
        print(f"UNSW-NB15 folder not found: {UNSW_DIR}")


if __name__ == "__main__":
    main()