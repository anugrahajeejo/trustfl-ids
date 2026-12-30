
import json
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from fl_common import set_parameters
from model import IDSNet
from train_mlp import evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"

NUM_CLIENTS = 3
NUM_ROUNDS = 20
SERVER_ADDRESS = "127.0.0.1:8081"


def load_validation_data():
    with np.load(PROCESSED / "validation_indices.npz") as data:
        indices = data["indices"].copy()

    with np.load(PROCESSED / "train.npz") as data:
        X = torch.from_numpy(data["X"][indices].copy())
        y = torch.from_numpy(data["y"][indices].copy()).float()

    return X, y


def score_client(parameters, X_val, y_val):
    model = IDSNet()
    set_parameters(model, parameters)

    metrics = evaluate(model, X_val, y_val)

    trust = (
        0.5 * metrics["f1_score"]
        + 0.5 * metrics["recall"]
    )

    return float(trust), metrics


class PoisonReputationFedAvg(FedAvg):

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

        clients = []

        for proxy, fit_result in results:

            cid = str(proxy.cid)

            arrays = fl.common.parameters_to_ndarrays(
                fit_result.parameters
            )

            trust, metrics = score_client(
                arrays,
                self.X_val,
                self.y_val,
            )

            previous = self.client_trust.get(cid, trust)
            smoothed_trust = 0.7 * previous + 0.3 * trust
            self.client_trust[cid] = smoothed_trust

            clients.append({
                "client_id": cid,
                "arrays": arrays,
                "num_examples": fit_result.num_examples,
                "trust": smoothed_trust,
                "f1": metrics["f1_score"],
                "recall": metrics["recall"],
            })

        raw_weights = np.array([
            max(client["trust"], 1e-6) * client["num_examples"]
            for client in clients
        ])

        weights = raw_weights / raw_weights.sum()

        aggregated_arrays = []

        for layer_index in range(len(clients[0]["arrays"])):

            layer = sum(
                weight * client["arrays"][layer_index]
                for weight, client in zip(weights, clients)
            )

            aggregated_arrays.append(layer)

        round_record = {
            "round": server_round,
            "clients": [
                {
                    "client_id": client["client_id"],
                    "trust": client["trust"],
                    "validation_f1": client["f1"],
                    "validation_recall": client["recall"],
                    "aggregation_weight": float(weight),
                }
                for client, weight in zip(clients, weights)
            ],
        }

        self.round_history.append(round_record)

        print(f"\nRound {server_round} reputation scores:")

        for client, weight in zip(clients, weights):
            print(
                f"Client {client['client_id']}: "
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


def main():

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    X_val, y_val = load_validation_data()

    print(f"Validation records: {len(y_val)}")
    print(f"Starting poisoning experiment with {NUM_CLIENTS} clients.")
    print("Client 2 should be the label-flipping client.")
    print(f"Server address: {SERVER_ADDRESS}")

    initial_model = IDSNet()

    initial_parameters = [
        tensor.detach().cpu().numpy()
        for tensor in initial_model.state_dict().values()
    ]

    strategy = PoisonReputationFedAvg(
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

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    if strategy.final_parameters is None:
        raise RuntimeError("No final model parameters were captured.")

    final_arrays = fl.common.parameters_to_ndarrays(
        strategy.final_parameters
    )

    final_model = IDSNet()
    set_parameters(final_model, final_arrays)

    model_path = MODELS / "federated_trust_poison.pt"
    history_path = RESULTS / "trust_history_poison.json"

    torch.save(final_model.state_dict(), model_path)

    with open(history_path, "w") as file:
        json.dump(strategy.round_history, file, indent=2)

    print("\nPoisoning experiment completed.")
    print(f"Saved model: {model_path}")
    print(f"Saved history: {history_path}")


if __name__ == "__main__":
    main()
