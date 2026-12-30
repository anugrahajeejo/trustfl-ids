
import argparse
import json
from pathlib import Path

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


class SavingPoisonFedAvg(FedAvg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):

        aggregated, metrics = super().aggregate_fit(
            server_round,
            results,
            failures,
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
        default=10,
    )

    parser.add_argument(
        "--server",
        default="127.0.0.1:8082",
    )

    args = parser.parse_args()

    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    experiment = "poison_fedavg"

    model_path = (
        MODEL_DIR /
        f"{experiment}_{args.partition}.pt"
    )

    history_path = (
        RESULTS_DIR /
        f"{experiment}_{args.partition}.json"
    )

    if model_path.exists() or history_path.exists():
        raise FileExistsError(
            "Output already exists. "
            "Will not overwrite previous results."
        )

    torch.manual_seed(42)

    initial_model = create_model()

    initial_parameters = get_parameters(initial_model)

    strategy = SavingPoisonFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=fl.common.ndarrays_to_parameters(
            initial_parameters
        ),
    )

    print(
        "\nStarting CIC-IDS2017 poisoned standard FedAvg",
        f"\nExperiment: {experiment}",
        f"\nPartition: {args.partition}",
        f"\nClients: {NUM_CLIENTS}",
        f"\nRounds: {args.rounds}",
        "\nClient 0: Honest",
        "\nClient 1: Honest",
        "\nClient 2: Label poisoning",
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
            "Check whether all three clients connected."
        )

    final_arrays = fl.common.parameters_to_ndarrays(
        strategy.final_parameters
    )

    final_model = create_model()

    set_parameters(final_model, final_arrays)

    torch.save(
        final_model.state_dict(),
        model_path,
    )

    metrics = {
        "dataset": "CIC-IDS2017 recovered CSV sample",
        "experiment": experiment,
        "method": "FedAvg with one label-poisoning client",
        "partition": args.partition,
        "num_clients": NUM_CLIENTS,
        "num_rounds": args.rounds,
        "malicious_client": 2,
        "poisoning_method": "Binary label flipping",
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }

    history_path.write_text(
        json.dumps(metrics, indent=4, default=str),
        encoding="utf-8",
    )

    print(f"\nGlobal model saved: {model_path}")
    print(f"Training history saved: {history_path}")
    print("\nPoisoned FedAvg training completed.", flush=True)


if __name__ == "__main__":
    main()
