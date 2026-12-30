
import argparse

import flwr as fl
import torch
from torch.utils.data import DataLoader

from unsw_fl_common import (
    create_model,
    get_parameters,
    set_parameters,
    train_local_model,
)

from unsw_trust_common import load_trust_client_data


class UNSWTrustClient(fl.client.NumPyClient):

    def __init__(self, client_id, poison=False):

        self.client_id = client_id
        self.poison = poison

        self.model = create_model()

        loader = load_trust_client_data(client_id)

        X_parts = []
        y_parts = []

        for X_batch, y_batch in loader:
            X_parts.append(X_batch)
            y_parts.append(y_batch)

        self.X = torch.cat(X_parts)
        self.y = torch.cat(y_parts)

        if self.poison:
            self.y = 1.0 - self.y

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
            f"[UNSW Trust Client {self.client_id}] "
            f"{'POISONED' if self.poison else 'HONEST'} "
            f"- Records: {self.num_examples}, "
            f"Loss: {loss:.4f}",
            flush=True,
        )

        return (
            get_parameters(self.model),
            self.num_examples,
            {
                "client_id": self.client_id,
                "train_loss": float(loss),
            },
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
        default="127.0.0.1:8083",
    )

    parser.add_argument(
        "--poison",
        action="store_true",
    )

    parser.add_argument(
        "--selftest",
        action="store_true",
    )

    args = parser.parse_args()

    if args.poison and args.client_id != 2:
        parser.error("Poisoning is only allowed for Client 2.")

    torch.manual_seed(42 + args.client_id)

    client = UNSWTrustClient(
        client_id=args.client_id,
        poison=args.poison,
    )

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
            f"\nSelftest OK: {n} examples, "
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
