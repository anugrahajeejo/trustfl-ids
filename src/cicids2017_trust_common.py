
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cicids2017_fl_common import (
    create_model,
    get_parameters,
    set_parameters,
    local_train,
)

from train_mlp import evaluate


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cicids2017" / "processed"

NUM_CLIENTS = 3
INPUT_FEATURES = 69


def load_trust_client_loader(
    client_id,
    partition="iid",
    batch_size=512,
):
    if client_id not in range(NUM_CLIENTS):
        raise ValueError("client_id must be 0, 1, or 2")

    if partition not in ("iid", "non_iid"):
        raise ValueError("Invalid partition.")

    partition_path = DATA_DIR / f"trust_partition_{partition}.npz"
    train_path = DATA_DIR / "train_trust.npz"

    with np.load(partition_path, allow_pickle=True) as data:
        indices = np.asarray(
            data["client_indices"][client_id],
            dtype=np.int64,
        ).copy()

    with np.load(train_path) as data:
        X = torch.from_numpy(
            data["X"][indices].astype(np.float32, copy=True)
        )

        y = torch.from_numpy(
            data["y"][indices].astype(np.float32, copy=True)
        )

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42 + client_id),
    )

    return loader, len(indices)


def load_validation_data():
    validation_path = DATA_DIR / "validation.npz"

    with np.load(validation_path) as data:
        X = torch.from_numpy(
            data["X"].astype(np.float32, copy=True)
        )

        y = torch.from_numpy(
            data["y"].astype(np.float32, copy=True)
        )

    return X, y


def evaluate_client(parameters, X_validation, y_validation):
    model = create_model()

    set_parameters(model, parameters)

    metrics = evaluate(
        model,
        X_validation,
        y_validation,
    )

    trust_score = (
        0.5 * metrics["f1_score"]
        + 0.5 * metrics["recall"]
    )

    metrics["trust_score"] = float(trust_score)

    return metrics


def aggregate_by_reputation(results, previous_trust):
    """
    Aggregate client model parameters using:
    data size * smoothed reputation.
    """

    if not results:
        return None, {}, previous_trust

    new_trust = {}
    weights = {}

    total_weight = 0.0

    for client_id, parameters, num_examples, trust in results:

        old_score = previous_trust.get(client_id, 1.0)

        smoothed_score = (
            0.7 * old_score
            + 0.3 * trust
        )

        new_trust[client_id] = smoothed_score

        weight = num_examples * smoothed_score

        weights[client_id] = weight
        total_weight += weight

    if total_weight <= 0:
        raise ValueError("Total aggregation weight must be positive.")

    normalized_weights = {
        client_id: weight / total_weight
        for client_id, weight in weights.items()
    }

    num_arrays = len(results[0][1])

    aggregated = []

    for layer_index in range(num_arrays):

        weighted_layer = None

        for client_id, parameters, _, _ in results:

            contribution = (
                parameters[layer_index]
                * normalized_weights[client_id]
            )

            if weighted_layer is None:
                weighted_layer = contribution.copy()
            else:
                weighted_layer += contribution

        aggregated.append(weighted_layer)

    return aggregated, normalized_weights, new_trust
