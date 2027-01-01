
import argparse

import flwr as fl
import torch
from opacus import PrivacyEngine

from fl_common import (
    DP_DELTA,
    DP_MAX_GRAD_NORM,
    DP_NOISE_MULTIPLIER,
    get_parameters,
    load_client_loader,
    local_train,
    local_train_dp,
    set_parameters,
)

from model import IDSNet

LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3


class IDSClient(fl.client.NumPyClient):

    def __init__(
        self,
        client_id,
        partition,
        seed=42,
        use_dp=False,
        noise_multiplier=DP_NOISE_MULTIPLIER,
        max_grad_norm=DP_MAX_GRAD_NORM,
        delta=DP_DELTA,
        total_rounds=20,
    ):

        self.client_id = client_id
        self.partition = partition
        self.seed = seed

        # Reproducible client model initialization
        torch.manual_seed(seed + client_id)
        self.model = IDSNet()

        # Load the correct seed-specific client partition
        self.loader, self.num_examples = load_client_loader(
            client_id=client_id,
            partition=partition,
            seed=seed,
        )

        self.use_dp = use_dp
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.delta = delta
        self.total_rounds = total_rounds

        # Persistent DP objects
        self.privacy_engine = None
        self.private_model = None
        self.optimizer = None
        self.private_loader = None

        if self.use_dp:

            self.privacy_engine = PrivacyEngine(
                accountant="rdp"
            )

            base_optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=LEARNING_RATE,
            )

            (
                self.private_model,
                self.optimizer,
                self.private_loader,
            ) = self.privacy_engine.make_private(
                module=self.model,
                optimizer=base_optimizer,
                data_loader=self.loader,
                noise_multiplier=self.noise_multiplier,
                max_grad_norm=self.max_grad_norm,
            )

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):

        # Receive global model weights
        set_parameters(self.model, parameters)

        if self.use_dp:

            loss = local_train_dp(
                private_model=self.private_model,
                optimizer=self.optimizer,
                private_loader=self.private_loader,
                epochs=LOCAL_EPOCHS,
            )

            epsilon = self.privacy_engine.get_epsilon(
                delta=self.delta
            )

            print(
                f"[client {self.client_id}] "
                f"DP training loss: {loss:.4f}, "
                f"cumulative RDP epsilon: {epsilon:.4f}"
            )

            metrics = {
                "train_loss": float(loss),
                "epsilon_cumulative_rdp": float(epsilon),
                "delta_total": float(self.delta),
            }

        else:

            loss = local_train(
                self.model,
                self.loader,
                epochs=LOCAL_EPOCHS,
                lr=LEARNING_RATE,
            )

            print(
                f"[client {self.client_id}] "
                f"trained on {self.num_examples} records, "
                f"loss {loss:.4f}"
            )

            metrics = {
                "train_loss": float(loss),
            }

        return (
            get_parameters(self.model),
            self.num_examples,
            metrics,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
    )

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

    parser.add_argument(
        "--server",
        default="127.0.0.1:8080",
    )

    parser.add_argument(
        "--selftest",
        action="store_true",
    )

    parser.add_argument(
        "--dp",
        action="store_true",
    )

    parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=DP_NOISE_MULTIPLIER,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=DP_MAX_GRAD_NORM,
    )

    parser.add_argument(
        "--delta",
        type=float,
        default=DP_DELTA,
    )

    parser.add_argument(
        "--total-rounds",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    if args.dp:

        if args.total_rounds <= 0:
            parser.error("--total-rounds must be greater than zero")

        if not 0 < args.delta < 1:
            parser.error("--delta must be between 0 and 1")

        if args.noise_multiplier <= 0:
            parser.error("--noise-multiplier must be positive")

        if args.max_grad_norm <= 0:
            parser.error("--max-grad-norm must be positive")

    torch.manual_seed(args.seed + args.client_id)

    client = IDSClient(
        client_id=args.client_id,
        partition=args.partition,
        seed=args.seed,
        use_dp=args.dp,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        delta=args.delta,
        total_rounds=args.total_rounds,
    )

    print(
        f"Client {args.client_id}: "
        f"partition={args.partition}, "
        f"seed={args.seed}, "
        f"records={client.num_examples}",
        flush=True,
    )

    if args.selftest:

        start = get_parameters(client.model)

        print("\nTesting training across two rounds...\n")

        for round_number in range(1, 3):

            new_params, n, metrics = client.fit(
                start,
                {},
            )

            start = new_params

            epsilon = metrics.get(
                "epsilon_cumulative_rdp",
                0.0,
            )

            print(
                f"Round {round_number} completed. "
                f"Cumulative epsilon: {epsilon:.4f}"
            )

        print("\nTwo-round selftest completed.")
        return

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
        insecure=True,
    )


if __name__ == "__main__":
    main()
