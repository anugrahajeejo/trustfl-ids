
import argparse

import flwr as fl
import torch

from unsw_fl_common import (
    create_model,
    get_parameters,
    load_client_data,
    set_parameters,
    train_local_model,
)


class UNSWClient(fl.client.NumPyClient):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = create_model()

        self.X, self.y = load_client_data(client_id)
        self.num_examples = len(self.y)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)

        loss = train_local_model(
            self.model,
            self.X,
            self.y,
        )

        print(
            f"[UNSW Client {self.client_id}] "
            f"Trained on {self.num_examples} records, "
            f"loss: {loss:.4f}"
        )

        return (
            get_parameters(self.model),
            self.num_examples,
            {"train_loss": float(loss)},
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
        choices=[0, 1, 2],
    )

    parser.add_argument(
        "--server",
        default="127.0.0.1:8080",
    )

    parser.add_argument(
        "--selftest",
        action="store_true",
    )

    args = parser.parse_args()

    torch.manual_seed(42 + args.client_id)

    client = UNSWClient(args.client_id)

    if args.selftest:
        start_parameters = get_parameters(client.model)

        new_parameters, n, metrics = client.fit(
            start_parameters,
            {},
        )

        changed = any(
            (old != new).any()
            for old, new in zip(start_parameters, new_parameters)
        )

        print(
            f"Selftest OK: {n} examples, "
            f"weights changed: {changed}, "
            f"metrics: {metrics}"
        )

        return

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
        insecure=True,
    )


if __name__ == "__main__":
    main()
