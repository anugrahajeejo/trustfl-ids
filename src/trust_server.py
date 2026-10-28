import json
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
from sklearn.metrics import f1_score, recall_score

from fl_common import set_parameters
from model import IDSNet
from train_mlp import evaluate, load_data

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"

NUM_CLIENTS = 3
NUM_ROUNDS = 20


def load_validation_data():
    """Load validation rows reserved from client training."""
    with np.load(PROCESSED / "validation_indices.npz") as data:
        indices = data["indices"].copy()

    with np.load(PROCESSED / "train.npz") as data:
        X = torch.from_numpy(data["X"][indices].copy())
        y = torch.from_numpy(data["y"][indices].copy()).float()

    return X, y


def parameters_to_model(parameters):
    """Create an IDS model from Flower's parameter arrays."""
    model = IDSNet()
    set_parameters(model, parameters)
    return model


def score_client(parameters, X_val, y_val):
    """Score an individual client's proposed model update."""
    model = parameters_to_model(parameters)
    metrics = evaluate(model, X_val, y_val)

    # Combine F1 and attack recall to discourage missed attacks.
    trust = (
        0.5 * metrics["f1_score"]
        + 0.5 * metrics["recall"]
    )

    return float(trust), metrics


class ReputationFedAvg(FedAvg):
    """Validation-based reputation-weighted federated aggregation."""

    def __init__(self, X_val, y_val, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.X_val = X_val
        self.y_val = y_val
        self.client_trust = {}
        self.round_history = []
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        scored_clients = []

        # Evaluate every client's returned model on the same validation set.
        for client_proxy, fit_result in results:
            client_id = str(client_proxy.cid)

            arrays = fl.common.parameters_to_ndarrays(
                fit_result.parameters
            )

            trust, metrics = score_client(
                arrays,
                self.X_val,
                self.y_val,
            )

            # Smooth trust to reduce abrupt changes between rounds.
            previous = self.client_trust.get(client_id, trust)
            smoothed_trust = 0.7 * previous + 0.3 * trust
            self.client_trust[client_id] = smoothed_trust

            scored_clients.append(
                {
                    "client_id": client_id,
                    "arrays": arrays,
                    "num_examples": fit_result.num_examples,
                    "trust": smoothed_trust,
                    "f1": metrics["f1_score"],
                    "recall": metrics["recall"],
                }
            )

        # Combine data size and reputation into normalized aggregation weights.
        raw_weights = np.array(
            [
                max(c["trust"], 1e-6) * c["num_examples"]
                for c in scored_clients
            ],
            dtype=float,
        )
        weights = raw_weights / raw_weights.sum()

        aggregated_arrays = []

        for layer_index in range(len(scored_clients[0]["arrays"])):
            layer = sum(
                weight * client["arrays"][layer_index]
                for weight, client in zip(weights, scored_clients)
            )
            aggregated_arrays.append(layer)

        self.round_history.append(
            {
                "round": server_round,
                "clients": [
                    {
                        "client_id": client["client_id"],
                        "trust": client["trust"],
                        "validation_f1": client["f1"],
                        "validation_recall": client["recall"],
                        "aggregation_weight": float(weight),
                    }
                    for client, weight in zip(scored_clients, weights)
                ],
            }
        )

        print(f"\nRound {server_round} reputation scores:")
        for client, weight in zip(scored_clients, weights):
            print(
                f"  Client {client['client_id']}: "
                f"trust={client['trust']:.4f}, "
                f"F1={client['f1']:.4f}, "
                f"recall={client['recall']:.4f}, "
                f"weight={weight:.4f}"
            )

        parameters = fl.common.ndarrays_to_parameters(
            aggregated_arrays
        )
        self.final_parameters = parameters
        return parameters, {}

    def configure_fit(self, server_round, parameters, client_manager):
        return super().configure_fit(
            server_round, parameters, client_manager
        )


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    X_val, y_val = load_validation_data()

    print(f"Validation records: {len(y_val)}")
    print(f"Validation attack rate: {y_val.mean().item():.4f}")

    initial_model = IDSNet()
    initial_parameters = [
        tensor.detach().cpu().numpy()
        for tensor in initial_model.state_dict().values()
    ]

    strategy = ReputationFedAvg(
        X_val,
        y_val,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=fl.common.ndarrays_to_parameters(
            initial_parameters
        ),
    )

    print(
        f"Starting reputation-based server: "
        f"{NUM_CLIENTS} clients, {NUM_ROUNDS} rounds",
        flush=True,
    )

    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    # Save the final global parameters captured by Flower.
    # A final aggregation occurs during the last training round.
    if strategy.round_history:
        # Recover the final global model by aggregating the last round's
        # weighted client models again.
        last_round = strategy.round_history[-1]
        final_arrays = None

        # The strategy saves the final aggregate below in the updated version.
        # This check prevents silently saving an untrained initialization.
        if not hasattr(strategy, "final_parameters"):
            raise RuntimeError(
                "Final parameters were not captured. "
                "Add final-parameter storage before saving the model."
            )

        final_arrays = fl.common.parameters_to_ndarrays(
            strategy.final_parameters
        )

        final_model = IDSNet()
        set_parameters(final_model, final_arrays)
        torch.save(final_model.state_dict(), MODELS / "federated_trust.pt")

        with open(RESULTS / "trust_history.json", "w") as file:
            json.dump(strategy.round_history, file, indent=2)

        print("Saved models/federated_trust.pt")
        print("Saved results/trust_history.json")
    else:
        print("No training rounds completed.")


if __name__ == "__main__":
    main()