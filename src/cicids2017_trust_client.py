
import argparse

import flwr as fl
import torch
from torch.utils.data import DataLoader, TensorDataset

from cicids2017_trust_common import (
    create_model,
    get_parameters,
    set_parameters,
    load_trust_client_loader,
    local_train,
)


LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3


class CICTrustClient(fl.client.NumPyClient):

    def __init__(self, client_id, partition, poison=False):

        self.client_id = client_id
        self.poison = poison

        self.model = create_model()

        self.loader, self.num_examples = load_trust_client_loader(
            client_id=client_id,
            partition=partition,
        )

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):

        set_parameters(self.model, parameters)

        if self.poison:

            if self.client_id != 2:
                raise ValueError(
                    "Only Client 2 is allowed to poison labels."
                )

            poisoned_batches = []

            for X, y in self.loader:
                poisoned_y = 1.0 - y
                poisoned_batches.append((X, poisoned_y))

            X_all = torch.cat(
                [batch[0] for batch in poisoned_batches]
            )

            y_all = torch.cat(
                [batch[1] for batch in poisoned_batches]
            )

            poisoned_loader = DataLoader(
                TensorDataset(X_all, y_all),
                batch_size=512,
                shuffle=True,
            )

            loss = local_train(
                self.model,
                poisoned_loader,
                epochs=LOCAL_EPOCHS,
                lr=LEARNING_RATE,
            )

            print(
                f"[CIC Client {self.client_id}] "
                f"POISONED training; "
                f"records={self.num_examples:,}; "
                f"loss={loss:.4f}",
                flush=True,
            )

        else:

            loss = local_train(
                self.model,
                self.loader,
                epochs=LOCAL_EPOCHS,
                lr=LEARNING_RATE,
            )

            print(
                f"[CIC Client {self.client_id}] "
                f"honest training; "
                f"records={self.num_examples:,}; "
                f"loss={loss:.4f}",
                flush=True,
            )

        return (
            get_parameters(self.model),
            self.num_examples,
            {
                "client_id": int(self.client_id),
                "train_loss": float(loss),
                "poisoned": bool(self.poison),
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
        "--partition",
        choices=["iid", "non_iid"],
        default="iid",
    )

    parser.add_argument(
        "--server",
        default="127.0.0.1:8081",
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
        parser.error(
            "--poison is permitted only for Client 2"
        )

    torch.manual_seed(42 + args.client_id)

    client = CICTrustClient(
        client_id=args.client_id,
        partition=args.partition,
        poison=args.poison,
    )

    if args.selftest:

        initial_parameters = get_parameters(client.model)

        new_parameters, count, metrics = client.fit(
            initial_parameters,
            {},
        )

        changed = any(
            not torch.equal(
                torch.as_tensor(before),
                torch.as_tensor(after),
            )
            for before, after in zip(
                initial_parameters,
                new_parameters,
            )
        )

        print("\nSelf-test completed.")
        print(f"Client ID: {args.client_id}")
        print(f"Poisoned: {args.poison}")
        print(f"Training records: {count:,}")
        print(f"Weights changed: {changed}")
        print(f"Metrics: {metrics}")

        return

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
        insecure=True,
    )


if __name__ == "__main__":
    main()
