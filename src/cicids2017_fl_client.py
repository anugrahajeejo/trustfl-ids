
import argparse

import flwr as fl
import torch

from cicids2017_fl_common import (
    create_model,
    get_parameters,
    load_client_loader,
    local_train,
    set_parameters,
)

LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3


class CICIDS2017Client(fl.client.NumPyClient):
    def __init__(self, client_id, partition):
        self.client_id = client_id
        self.model = create_model()

        self.loader, self.num_examples = load_client_loader(
            client_id=client_id,
            partition=partition,
        )

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)

        loss = local_train(
            self.model,
            self.loader,
            epochs=LOCAL_EPOCHS,
            lr=LEARNING_RATE,
        )

        print(
            f"[CIC Client {self.client_id}] "
            f"trained on {self.num_examples:,} records; "
            f"loss={loss:.4f}",
            flush=True,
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
        "--partition",
        choices=["iid", "non_iid"],
        default="iid",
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

    client = CICIDS2017Client(
        client_id=args.client_id,
        partition=args.partition,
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

        print("Self-test completed.")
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