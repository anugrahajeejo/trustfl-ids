
import argparse
import json
from pathlib import Path

import flwr as fl
import numpy as np
import torch

from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from cicids2017_trust_common import (
    create_model,
    get_parameters,
    set_parameters,
    load_validation_data,
    evaluate_client,
    aggregate_by_reputation,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "cicids2017"
RESULTS_DIR = ROOT / "results" / "cicids2017"

NUM_CLIENTS = 3
DEFAULT_ROUNDS = 10

TRUST_SMOOTHING = 0.7


class ReputationFedAvg(FedAvg):

    def __init__(
        self,
        validation_X,
        validation_y,
        experiment,
        partition,
        *args,
        **kwargs,
    ):

        super().__init__(*args, **kwargs)

        self.validation_X = validation_X
        self.validation_y = validation_y

        self.experiment = experiment
        self.partition = partition

        self.previous_trust = {
            client_id: 1.0
            for client_id in range(NUM_CLIENTS)
        }

        self.final_parameters = None
        self.round_history = []

    def aggregate_fit(self, server_round, results, failures):

        if failures:
            raise RuntimeError(
                f"Round {server_round} had failed clients."
            )

        if len(results) != NUM_CLIENTS:
            raise RuntimeError(
                f"Round {server_round}: expected "
                f"{NUM_CLIENTS} clients, received {len(results)}."
            )

        client_results = []

        for client_proxy, fit_result in results:

            client_id = int(
                fit_result.metrics["client_id"]
            )

            if client_id not in range(NUM_CLIENTS):
                raise ValueError("Invalid client ID received.")

            parameters = parameters_to_ndarrays(
                fit_result.parameters
            )

            metrics = evaluate_client(
                parameters,
                self.validation_X,
                self.validation_y,
            )

            trust = metrics["trust_score"]

            client_results.append(
                (
                    client_id,
                    parameters,
                    fit_result.num_examples,
                    trust,
                )
            )

            print(
                f"Round {server_round} | Client {client_id} | "
                f"F1={metrics['f1_score']:.4f} | "
                f"Recall={metrics['recall']:.4f} | "
                f"Trust={trust:.4f}",
                flush=True,
            )

        client_ids = [
            item[0] for item in client_results
        ]

        if len(set(client_ids)) != NUM_CLIENTS:
            raise RuntimeError(
                "Duplicate or missing client IDs."
            )

        aggregated, weights, new_trust = aggregate_by_reputation(
            client_results,
            self.previous_trust,
        )

        self.previous_trust = new_trust

        self.final_parameters = aggregated

        round_record = {
            "round": server_round,
            "clients": {},
        }

        for client_id, parameters, num_examples, trust in client_results:

            round_record["clients"][str(client_id)] = {
                "num_examples": int(num_examples),
                "validation_trust": float(trust),
                "smoothed_trust": float(new_trust[client_id]),
                "aggregation_weight": float(weights[client_id]),
            }

        self.round_history.append(round_record)

        print(
            f"\nRound {server_round} aggregation weights: "
            f"{weights}\n",
            flush=True,
        )

        return ndarrays_to_parameters(aggregated), {}

    def save_history(self, rounds):

        history_path = (
            RESULTS_DIR /
            f"trust_{self.experiment}_{self.partition}.json"
        )

        history = {
            "dataset": "CIC-IDS2017 recovered CSV sample",
            "method": "Reputation-Based Federated Averaging",
            "experiment": self.experiment,
            "partition": self.partition,
            "num_clients": NUM_CLIENTS,
            "num_rounds": rounds,
            "trust_formula": "0.5 * F1 + 0.5 * attack_recall",
            "trust_smoothing": TRUST_SMOOTHING,
            "round_history": self.round_history,
        }

        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

        return history_path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid"],
        default="iid",
    )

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
        default="127.0.0.1:8081",
    )

    args = parser.parse_args()

    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = (
        MODEL_DIR /
        f"trust_{args.experiment}_{args.partition}.pt"
    )

    history_path = (
        RESULTS_DIR /
        f"trust_{args.experiment}_{args.partition}.json"
    )

    if model_path.exists() or history_path.exists():
        raise FileExistsError(
            "Trust experiment output already exists. "
            "Choose a new experiment name before proceeding."
        )

    torch.manual_seed(42)
    np.random.seed(42)

    validation_X, validation_y = load_validation_data()

    initial_model = create_model()
    initial_parameters = get_parameters(initial_model)

    strategy = ReputationFedAvg(
        validation_X=validation_X,
        validation_y=validation_y,
        experiment=args.experiment,
        partition=args.partition,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            initial_parameters
        ),
    )

    print(
        "\nStarting CIC-IDS2017 reputation-based federated training",
        f"\nExperiment: {args.experiment}",
        f"\nPartition: {args.partition}",
        f"\nClients: {NUM_CLIENTS}",
        f"\nRounds: {args.rounds}",
        f"\nValidation records: {len(validation_y):,}",
        flush=True,
    )

    fl.server.start_server(
        server_address=args.server,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    if strategy.final_parameters is None:
        raise RuntimeError(
            "Federated training did not produce a global model."
        )

    final_model = create_model()

    set_parameters(
        final_model,
        strategy.final_parameters,
    )

    torch.save(final_model.state_dict(), model_path)

    saved_history = strategy.save_history(args.rounds)

    print("\nTraining completed successfully.")
    print(f"Model saved: {model_path}")
    print(f"History saved: {saved_history}")


if __name__ == "__main__":
    main()
