
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "cicids2017"
    / "raw"
    / "combine.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "cicids2017"
    / "interim"
)

OUTPUT_CSV = OUTPUT_DIR / "cicids2017_sampled_v1.csv"

CHUNK_SIZE = 25_000
TARGET_BENIGN = 194_861
RANDOM_STATE = 42


def main():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_CSV}"
        )

    if OUTPUT_CSV.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_CSV}\n"
            "Do not overwrite it automatically."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # PASS 1: Count benign and attack records
    # --------------------------------------------------

    print("\nPASS 1: Counting dataset labels...")

    benign_count = 0
    attack_count = 0
    missing_count = 0

    label_reader = pd.read_csv(
        INPUT_CSV,
        usecols=lambda name: name.strip() == "Label",
        chunksize=CHUNK_SIZE,
    )

    for chunk in label_reader:

        labels = (
            chunk.iloc[:, 0]
            .astype("string")
            .str.strip()
        )

        missing = labels.isna()

        benign = (
            labels.str.casefold() == "benign"
        ).fillna(False)

        benign_count += int(benign.sum())
        attack_count += int((~benign & ~missing).sum())
        missing_count += int(missing.sum())

    sample_size = min(TARGET_BENIGN, benign_count)

    print(f"Benign records: {benign_count:,}")
    print(f"Attack records: {attack_count:,}")
    print(f"Missing labels: {missing_count:,}")
    print(f"Benign sample target: {sample_size:,}")

    if sample_size == 0:
        raise ValueError("No benign records available.")

    # --------------------------------------------------
    # PASS 2: Uniform random sampling of benign rows
    # --------------------------------------------------

    print("\nPASS 2: Selecting benign records...")

    rng = np.random.default_rng(RANDOM_STATE)

    best_scores = np.empty(0, dtype=np.float64)
    best_indices = np.empty(0, dtype=np.int64)

    row_offset = 0

    label_reader = pd.read_csv(
        INPUT_CSV,
        usecols=lambda name: name.strip() == "Label",
        chunksize=CHUNK_SIZE,
    )

    for chunk in label_reader:

        labels = (
            chunk.iloc[:, 0]
            .astype("string")
            .str.strip()
        )

        benign = (
            labels.str.casefold() == "benign"
        ).fillna(False).to_numpy()

        local_positions = np.flatnonzero(benign)

        if len(local_positions) > 0:

            global_indices = (
                local_positions + row_offset
            )

            random_scores = rng.random(
                len(global_indices)
            )

            candidate_scores = np.concatenate(
                [best_scores, random_scores]
            )

            candidate_indices = np.concatenate(
                [best_indices, global_indices]
            )

            if len(candidate_scores) > sample_size:

                keep = np.argpartition(
                    candidate_scores,
                    sample_size - 1,
                )[:sample_size]

                best_scores = candidate_scores[keep]
                best_indices = candidate_indices[keep]

            else:
                best_scores = candidate_scores
                best_indices = candidate_indices

        row_offset += len(chunk)

    if len(best_indices) != sample_size:
        raise RuntimeError(
            "Benign sampling did not produce the expected number."
        )

    selected_indices = np.sort(best_indices)

    print(
        f"Selected benign records: "
        f"{len(selected_indices):,}"
    )

    # --------------------------------------------------
    # PASS 3: Save all attacks + selected benign records
    # --------------------------------------------------

    print("\nPASS 3: Writing sampled dataset...")

    row_offset = 0
    header_written = False

    data_reader = pd.read_csv(
        INPUT_CSV,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk in data_reader:

        chunk.columns = (
            chunk.columns.str.strip()
        )

        if "Label" not in chunk.columns:
            raise ValueError("Label column not found.")

        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
        )

        missing = labels.isna()

        benign = (
            labels.str.casefold() == "benign"
        ).fillna(False).to_numpy()

        attacks = (
            ~benign & ~missing.to_numpy()
        )

        current_indices = np.arange(
            row_offset,
            row_offset + len(chunk),
            dtype=np.int64,
        )

        selected_benign = (
            benign
            & np.isin(current_indices, selected_indices)
        )

        keep_rows = attacks | selected_benign

        selected_chunk = chunk.loc[keep_rows].copy()

        if not selected_chunk.empty:

            selected_chunk.to_csv(
                OUTPUT_CSV,
                mode="w" if not header_written else "a",
                header=not header_written,
                index=False,
            )

            header_written = True

        row_offset += len(chunk)

        print(
            f"Processed {row_offset:,} source records..."
        )

    if not header_written:
        raise RuntimeError("No records were written.")

    expected_total = attack_count + sample_size

    print("\nSAMPLING COMPLETED")
    print("------------------------------")
    print(f"Benign retained: {sample_size:,}")
    print(f"Attacks retained: {attack_count:,}")
    print(f"Expected total: {expected_total:,}")
    print(f"Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
