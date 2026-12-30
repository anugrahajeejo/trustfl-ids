
import argparse

import flwr as fl
import torch
from torch.utils.data import DataLoader, TensorDataset

from fl_common import (
    get_parameters,
    load_client_loader,
    local_train,
    set_parameters,
)
from model import IDSNet

LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3


class PoisonedIDSClient(fl.client.NumPyClient):

    def __init__(self, client_id, partition, poison=False):
        self.client_id = client_id
        self.poison = poison

        self.model = IDSNet()

        original_loader, self.num_examples = load_client_loader(
            client_id,
            partition,
        )

        if self.poison:
            # Simulate a label-flipping poisoning attack.
            X, y = original_loader.dataset.tensors
            poisoned_y = 1.0 - y

            generator = torch.Generator().manual_seed(42 + client_id)

            self.loader = DataLoader(
                TensorDataset(X, poisoned_y),
                batch_size=original_loader.batch_size,
                shuffle=True,
                generator=generator,
            )

            print(
                f"WARNING: Client {client_id} is POISONED. "
                f"All {self.num_examples} training labels are reversed."
            )
        else:
            self.loader = original_loader
            print(
                f"Client {client_id} is training normally "
                f"on {self.num_examples} records."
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
            f"[client {self.client_id}] "
            f"loss={loss:.4f}, poisoned={self.poison}"
        )

        return (
            get_parameters(self.model),
            self.num_examples,
            {"train_loss": float(loss)},
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--client-id", type=int, required=True)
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
        help="Enable label-flipping poisoning for this client.",
    )

    args = parser.parse_args()

    if args.poison and args.client_id != 2:
        parser.error("For this experiment, only client 2 should be poisoned.")

    torch.manual_seed(42 + args.client_id)

    client = PoisonedIDSClient(
        client_id=args.client_id,
        partition=args.partition,
        poison=args.poison,
    )

    fl.client.start_client(
        server_address=args.server,
        client=client.to_client(),
        insecure=True,
    )


if __name__ == "__main__":
    main()
