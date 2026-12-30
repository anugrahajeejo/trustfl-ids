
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

NOISE_MULTIPLIER = 1.0
MAX_GRAD_NORM = 1.0
DELTA = 1e-5


def aggregate_dp_metrics(metrics):
    """Aggregate training loss and cumulative RDP privacy metrics."""

    if not metrics:
        return {}

    total_examples = sum(
        num_examples for num_examples, _ in metrics
    )

    weighted_loss = sum(
        num_examples * values.get("train_loss", 0.0)
        for num_examples, values in metrics
    ) / max(total_examples, 1)

    max_cumulative_epsilon = max(
        values.get("epsilon_cumulative_rdp", 0.0)
        for _, values in metrics
    )

    return {
        "train_loss": float(weighted_loss),
        "max_client_cumulative_epsilon_rdp": float(
            max_cumulative_epsilon
        ),
        "delta_total": float(DELTA),
    }


class SavingDPFedAvg(FedAvg):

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

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    initial_model = IDSNet()

    initial_parameters = get_parameters(initial_model)

    strategy = SavingDPFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=fl.common.ndarrays_to_parameters(
            initial_parameters
        ),
        fit_metrics_aggregation_fn=aggregate_dp_metrics,
    )

    print(
        f"Starting DP federated server: "
        f"{NUM_CLIENTS} clients, {NUM_ROUNDS} rounds",
        flush=True,
    )

    history = fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=ServerConfig(
            num_rounds=NUM_ROUNDS
        ),
        strategy=strategy,
    )

    # Save the final global model.
    if strategy.final_parameters is not None:

        final_arrays = fl.common.parameters_to_ndarrays(
            strategy.final_parameters
        )

        final_model = IDSNet()

        set_parameters(
            final_model,
            final_arrays,
        )

        model_path = MODELS / "federated_dp_iid.pt"

        torch.save(
            final_model.state_dict(),
            model_path,
        )

        print(f"DP global model saved to {model_path}")

    else:
        print("WARNING: No aggregated DP model was received.")

    # Save training history.
    metrics = {
        "model": "DP-FedAvg",
        "dataset": "NSL-KDD",
        "num_clients": NUM_CLIENTS,
        "num_rounds": NUM_ROUNDS,
        "partition": "iid",
        "privacy_method": "DP-SGD (Opacus RDP Accountant)",
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": DELTA,
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }

    history_path = RESULTS / "fl_history_dp_iid.json"

    with open(history_path, "w") as f:
        json.dump(
            metrics,
            f,
            indent=2,
            default=str,
        )

    print("DP federated training finished.")
    print(f"History saved to {history_path}")


if __name__ == "__main__":
    main()
