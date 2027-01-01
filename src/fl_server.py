
import argparse
import json
from pathlib import Path

import flwr as fl
import torch
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from model import IDSNet
from fl_common import get_parameters, set_parameters

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

NUM_CLIENTS = 3
NUM_ROUNDS = 20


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
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    partition = args.partition
    seed = args.seed

    # Reproducible server-side model initialization
    torch.manual_seed(seed)

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    initial_model = IDSNet()
    initial_parameters = get_parameters(initial_model)

    strategy = SavingFedAvg(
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
        f"Starting federated server: {NUM_CLIENTS} clients, "
        f"{NUM_ROUNDS} rounds, partition={partition}, seed={seed}",
        flush=True,
    )

    history = fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    if strategy.final_parameters is not None:
        final_arrays = fl.common.parameters_to_ndarrays(
            strategy.final_parameters
        )

        final_model = IDSNet()
        set_parameters(final_model, final_arrays)

        model_path = (
            MODELS / f"federated_{partition}_seed_{seed}.pt"
        )

        torch.save(final_model.state_dict(), model_path)

        print(f"Global model saved to {model_path}")

    else:
        print("WARNING: No aggregated model parameters were received.")

    metrics = {
        "num_clients": NUM_CLIENTS,
        "num_rounds": NUM_ROUNDS,
        "partition": partition,
        "seed": seed,
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }

    history_path = (
        RESULTS / f"fl_history_{partition}_seed_{seed}.json"
    )

    with open(history_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("Federated training finished.")
    print(f"History saved to {history_path}")


if __name__ == "__main__":
    main()
