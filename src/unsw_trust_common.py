
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from unsw_fl_common import (
    BATCH_SIZE,
    create_model,
    get_parameters,
    set_parameters,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "unsw_nb15" / "processed"

NUM_CLIENTS = 3
INPUT_FEATURES = 194


def load_trust_client_data(client_id, batch_size=BATCH_SIZE):

    with np.load(DATA_DIR / "train_trust.npz") as data:
        X = data["X"]
        y = data["y"]

    with np.load(DATA_DIR / "trust_partition_iid.npz") as partitions:
        indices = partitions[f"client_{client_id}"]

    X_client = torch.from_numpy(X[indices])
    y_client = torch.from_numpy(y[indices]).float()

    dataset = TensorDataset(X_client, y_client)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
    )


def load_validation_data():

    with np.load(DATA_DIR / "validation.npz") as data:
        X = torch.from_numpy(data["X"])
        y = torch.from_numpy(data["y"]).float()

    return X, y


def evaluate_client(parameters, X_validation, y_validation):

    model = create_model()
    set_parameters(model, parameters)

    model.eval()

    with torch.no_grad():
        logits = model(X_validation)
        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= 0.5
        ).int().cpu().numpy()

    actual = y_validation.int().cpu().numpy()

    f1 = f1_score(
        actual,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        actual,
        predictions,
        zero_division=0,
    )

    trust_score = 0.5 * f1 + 0.5 * recall

    return {
        "f1": float(f1),
        "recall": float(recall),
        "trust_score": float(trust_score),
    }


def aggregate_by_reputation(results, previous_trust):

    # Each result contains:
    # client_id, parameters, num_examples, trust_score

    smoothed_trust = {}
    raw_weights = {}

    for client_id, result in results:

        trust = result["trust_score"]

        old_trust = previous_trust.get(client_id, 1.0)

        smoothed = 0.7 * old_trust + 0.3 * trust

        smoothed_trust[client_id] = smoothed

        raw_weights[client_id] = (
            result["num_examples"] * smoothed
        )

    total_weight = sum(raw_weights.values())

    if total_weight <= 0:
        raise ValueError("Total aggregation weight must be positive.")

    normalized_weights = {
        client_id: weight / total_weight
        for client_id, weight in raw_weights.items()
    }

    if not results:
        raise ValueError("No client results received.")

    parameter_sets = {
        client_id: result["parameters"]
        for client_id, result in results
    }

    first_parameters = next(iter(parameter_sets.values()))

    aggregated_parameters = []

    for layer_index in range(len(first_parameters)):

        weighted_layer = sum(
            normalized_weights[client_id]
            * parameters[layer_index]
            for client_id, parameters in parameter_sets.items()
        )

        aggregated_parameters.append(weighted_layer)

    return (
        aggregated_parameters,
        smoothed_trust,
        normalized_weights,
    )


if __name__ == "__main__":

    print("Testing UNSW trust common module...")

    X_validation, y_validation = load_validation_data()

    print("Validation shape:", tuple(X_validation.shape))
    print("Validation labels:", tuple(y_validation.shape))

    for client_id in range(NUM_CLIENTS):

        loader = load_trust_client_data(client_id)

        print(
            f"Client {client_id}: "
            f"{len(loader.dataset)} training records"
        )

    model = create_model()
    base_parameters = get_parameters(model)

    evaluation = evaluate_client(
        base_parameters,
        X_validation,
        y_validation,
    )

    print("\nInitial model validation:")
    print(evaluation)

    print("\nTesting actual reputation aggregation...")

    sample_trust = [0.90, 0.85, 0.30]
    sample_results = []

    for client_id, trust in enumerate(sample_trust):

        # Create different sample parameters for each client.
        client_parameters = [
            array + (client_id + 1) * 0.01
            for array in base_parameters
        ]

        sample_results.append(
            (
                client_id,
                {
                    "parameters": client_parameters,
                    "num_examples": 100,
                    "trust_score": trust,
                },
            )
        )

    previous_trust = {
        0: 1.0,
        1: 1.0,
        2: 1.0,
    }

    aggregated, smoothed, weights = aggregate_by_reputation(
        sample_results,
        previous_trust,
    )

    print("\nSmoothed trust scores:")
    print(smoothed)

    print("\nNormalized aggregation weights:")
    print(weights)

    print("\nTotal aggregation weight:", sum(weights.values()))

    print("\nAggregated parameter layers:", len(aggregated))

    assert len(aggregated) == len(base_parameters)
    assert abs(sum(weights.values()) - 1.0) < 1e-8
    assert weights[0] > weights[2]
    assert weights[1] > weights[2]

    print("\nALL UNSW TRUST COMMON TESTS PASSED.")
