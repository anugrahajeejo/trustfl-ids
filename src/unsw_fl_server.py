
import json
from pathlib import Path

import flwr as fl
import torch
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

from unsw_fl_common import create_model, get_parameters, set_parameters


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
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    initial_model = create_model()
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
        f"Starting UNSW-NB15 federated server: "
        f"{NUM_CLIENTS} clients, {NUM_ROUNDS} rounds",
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

        final_model = create_model()
        set_parameters(final_model, final_arrays)

        torch.save(
            final_model.state_dict(),
            MODELS / "unsw_federated_iid.pt",
        )

        print(
            f"Global model saved to "
            f"{MODELS / 'unsw_federated_iid.pt'}"
        )
    else:
        print("WARNING: No aggregated model parameters were received.")

    metrics = {
        "dataset": "UNSW-NB15",
        "num_clients": NUM_CLIENTS,
        "num_rounds": NUM_ROUNDS,
        "partition": "iid",
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }

    with open(
        RESULTS / "unsw_fl_history_iid.json", "w"
    ) as f:
        json.dump(metrics, f, indent=2, default=str)

    print("UNSW-NB15 federated training finished.")
    print(
        f"History saved to "
        f"{RESULTS / 'unsw_fl_history_iid.json'}"
    )


if __name__ == "__main__":
    main()
