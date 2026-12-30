
import argparse
import json
from pathlib import Path

import flwr as fl
import torch

from flwr.common import parameters_to_ndarrays
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from unsw_fl_common import create_model, set_parameters

from unsw_trust_common import (
    NUM_CLIENTS,
    aggregate_by_reputation,
    evaluate_client,
    load_validation_data,
)


ROOT = Path(__file__).resolve().parents[1]

MODELS = ROOT / "models"
RESULTS = ROOT / "results"

DEFAULT_ROUNDS = 10


class ReputationFedAvg(FedAvg):

    def __init__(
        self,
        validation_X,
        validation_y,
        experiment,
        rounds,
        *args,
        **kwargs,
    ):

        super().__init__(*args, **kwargs)

        self.validation_X = validation_X
        self.validation_y = validation_y

        self.experiment = experiment
        self.rounds = rounds

        self.previous_trust = {
            client_id: 1.0
            for client_id in range(NUM_CLIENTS)
        }

        self.round_history = []
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):

        print(
            f"\n========== TRUST ROUND {server_round} ==========",
            flush=True,
        )

        if failures:
            raise RuntimeError(
                f"Client failures detected: {len(failures)}"
            )

        if len(results) != NUM_CLIENTS:
            raise RuntimeError(
                f"Expected {NUM_CLIENTS} clients, "
                f"received {len(results)}"
            )

        evaluated_results = []
        round_clients = []

        for client_proxy, fit_result in results:

            client_id = int(
                fit_result.metrics["client_id"]
            )

            parameters = parameters_to_ndarrays(
                fit_result.parameters
            )

            evaluation = evaluate_client(
                parameters,
                self.validation_X,
                self.validation_y,
            )

            result = {
                "parameters": parameters,
                "num_examples": fit_result.num_examples,
                "trust_score": evaluation["trust_score"],
            }

            evaluated_results.append(
                (client_id, result)
            )

            round_clients.append({
                "client_id": client_id,
                "num_examples": fit_result.num_examples,
                "validation_f1": evaluation["f1"],
                "validation_recall": evaluation["recall"],
                "trust_score": evaluation["trust_score"],
            })

            print(
                f"Client {client_id}: "
                f"F1={evaluation['f1']:.4f}, "
                f"Recall={evaluation['recall']:.4f}, "
                f"Trust={evaluation['trust_score']:.4f}",
                flush=True,
            )

        if len({
            item["client_id"] for item in round_clients
        }) != NUM_CLIENTS:
            raise RuntimeError("Duplicate or missing client IDs.")

        (
            aggregated_parameters,
            smoothed_trust,
            aggregation_weights,
        ) = aggregate_by_reputation(
            evaluated_results,
            self.previous_trust,
        )

        for client_id, score in smoothed_trust.items():
            self.previous_trust[client_id] = score

        for item in round_clients:

            client_id = item["client_id"]

            item["smoothed_trust"] = smoothed_trust[client_id]

            item["aggregation_weight"] = (
                aggregation_weights[client_id]
            )

            print(
                f"Client {client_id}: "
                f"Smoothed trust={item['smoothed_trust']:.4f}, "
                f"Weight={item['aggregation_weight']:.4%}",
                flush=True,
            )

        self.round_history.append({
            "round": server_round,
            "clients": round_clients,
        })

        self.final_parameters = aggregated_parameters

        aggregated = fl.common.ndarrays_to_parameters(
            aggregated_parameters
        )

        return aggregated, {}

    def save_outputs(self):

        if self.final_parameters is None:
            raise RuntimeError("No final model parameters available.")

        model = create_model()
        set_parameters(model, self.final_parameters)

        model_path = (
            MODELS / f"unsw_trust_{self.experiment}_iid.pt"
        )

        history_path = (
            RESULTS / f"unsw_trust_{self.experiment}_iid.json"
        )

        torch.save(model.state_dict(), model_path)

        history = {
            "dataset": "UNSW-NB15",
            "method": "Reputation-based Federated Averaging",
            "experiment": self.experiment,
            "partition": "iid",
            "num_clients": NUM_CLIENTS,
            "num_rounds": self.rounds,
            "trust_formula": "0.5 * F1 + 0.5 * Recall",
            "trust_smoothing": "0.7 * previous + 0.3 * current",
            "aggregation_formula": "num_examples * smoothed_trust",
            "history": self.round_history,
        }

        with open(history_path, "w") as file:
            json.dump(history, file, indent=2)

        print("\n========== SAVED TRUST EXPERIMENT ==========")
        print("Model:", model_path)
        print("History:", history_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiment",
        choices=["honest", "poison"],
        required=True,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
    )

    parser.add_argument(
        "--server",
        default="127.0.0.1:8083",
    )

    args = parser.parse_args()

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    model_path = MODELS / f"unsw_trust_{args.experiment}_iid.pt"
    history_path = RESULTS / f"unsw_trust_{args.experiment}_iid.json"

    if model_path.exists() or history_path.exists():
        raise FileExistsError(
            "Experiment output already exists. "
            "Will not overwrite existing files."
        )

    validation_X, validation_y = load_validation_data()

    initial_model = create_model()

    initial_parameters = fl.common.ndarrays_to_parameters(
        [
            value.cpu().numpy().copy()
            for value in initial_model.state_dict().values()
        ]
    )

    strategy = ReputationFedAvg(
        validation_X=validation_X,
        validation_y=validation_y,
        experiment=args.experiment,
        rounds=args.rounds,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=initial_parameters,
    )

    print(
        f"\nStarting UNSW-NB15 reputation-based server\n"
        f"Experiment: {args.experiment}\n"
        f"Clients: {NUM_CLIENTS}\n"
        f"Rounds: {args.rounds}\n"
        f"Address: {args.server}",
        flush=True,
    )

    fl.server.start_server(
        server_address=args.server,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    strategy.save_outputs()

    print("\nUNSW trust federated experiment completed.")


if __name__ == "__main__":
    main()
