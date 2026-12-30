import pandas as pd
import numpy as np

path = r"C:\Users\USER\federated-ids\data\combine.csv"

minimum = {}
maximum = {}
valid_counts = {}
infinite_counts = {}

for chunk in pd.read_csv(path, chunksize=100000, low_memory=False):
    chunk.columns = chunk.columns.str.strip()
    features = chunk.drop(columns=["Label"])

    for col in features.columns:
        values = pd.to_numeric(features[col], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()

        valid_counts[col] = valid_counts.get(col, 0) + len(finite)
        infinite_counts[col] = infinite_counts.get(col, 0) + int(np.isinf(values).sum())

        if len(finite):
            current_min = finite.min()
            current_max = finite.max()

            minimum[col] = min(minimum.get(col, current_min), current_min)
            maximum[col] = max(maximum.get(col, current_max), current_max)

print("\n========== FEATURE INSPECTION ==========")

for col in minimum:
    status = "CONSTANT" if minimum[col] == maximum[col] else "VARYING"
    print(f"{col}: {status} | min={minimum[col]} | max={maximum[col]} | valid={valid_counts[col]:,} | infinite={infinite_counts[col]:,}")

print("\nTotal feature columns:", len(minimum))
print("All-invalid columns:", 78 - len(minimum))
print("Constant columns:", sum(minimum[c] == maximum[c] for c in minimum))
