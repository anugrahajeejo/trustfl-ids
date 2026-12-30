
import argparse
from pathlib import Path
import json

import flwr as fl
import torch
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from cicids2017_fl_common import (
    create_model,
    get_parameters,
    set_parameters,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "cicids2017"
RESULTS_DIR = ROOT / "results" / "cicids2017"

NUM_CLIENTS = 3
NUM_ROUNDS = 10
EXPERIMENT = "recovered_csv_v1"


class SavingFedAvg(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated, metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated is not None:
            self.final_parameters = aggregated

        return aggregated, metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--partition",
        choices=["iid", "non_iid"],
        default="iid",
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=NUM_ROUNDS,
    )

    parser.add_argument(
        "--server",
        default="127.0.0.1:8080",
    )

    args = parser.parse_args()

    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = (
        MODEL_DIR /
        f"fedavg_{EXPERIMENT}_{args.partition}.pt"
    )

    history_path = (
        RESULTS_DIR /
        f"fedavg_{EXPERIMENT}_{args.partition}.json"
    )

    # Protect previous experiment results.
    if model_path.exists() or history_path.exists():
        raise FileExistsError(
            "Output already exists. "
            "Choose a new experiment identifier before proceeding."
        )

    torch.manual_seed(42)

    initial_model = create_model()
    initial_parameters = get_parameters(initial_model)

    strategy = SavingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=fl.common.ndarrays_to_parameters(
            initial_parameters
        ),
    )

    print(
        f"Starting CIC-IDS2017 FedAvg\n"
        f"Experiment: {EXPERIMENT}\n"
        f"Clients: {NUM_CLIENTS}\n"
        f"Rounds: {args.rounds}\n"
        f"Partition: {args.partition}",
        flush=True,
    )

    history = fl.server.start_server(
        server_address=args.server,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    if strategy.final_parameters is None:
        raise RuntimeError(
            "No global model was produced. "
            "Check that all three clients connected successfully."
        )

    final_arrays = fl.common.parameters_to_ndarrays(
        strategy.final_parameters
    )

    final_model = create_model()
    set_parameters(final_model, final_arrays)

    torch.save(final_model.state_dict(), model_path)

    metrics = {
        "dataset": "CIC-IDS2017 recovered CSV sample",
        "experiment": EXPERIMENT,
        "method": "FedAvg",
        "partition": args.partition,
        "num_clients": NUM_CLIENTS,
        "num_rounds": args.rounds,
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, default=str)

    print(f"\nGlobal model saved to: {model_path}")
    print(f"Training history saved to: {history_path}")
    print("Federated training completed.", flush=True)


if __name__ == "__main__":
    main()
