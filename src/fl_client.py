import argparse

import flwr as fl
import torch

from fl_common import (
    get_parameters,
    load_client_loader,
    local_train,
    set_parameters,
)
from model import IDSNet

LOCAL_EPOCHS = 1
LEARNING_RATE = 1e-3


class IDSClient(fl.client.NumPyClient):
    def __init__(self, client_id, partition):
        self.client_id = client_id
        self.model = IDSNet()
        self.loader, self.num_examples = load_client_loader(client_id, partition)

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        loss = local_train(
            self.model, self.loader, epochs=LOCAL_EPOCHS, lr=LEARNING_RATE
        )
        print(f"[client {self.client_id}] trained on {self.num_examples} records, loss {loss:.4f}")
        return get_parameters(self.model), self.num_examples, {"train_loss": float(loss)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--server", default="127.0.0.1:8080")
    parser.add_argument("--selftest", action="store_true",
                        help="run one local fit without a server, then exit")
    args = parser.parse_args()

    torch.manual_seed(42 + args.client_id)
    client = IDSClient(args.client_id, args.partition)

    if args.selftest:
        start = get_parameters(IDSNet())
        new_params, n, metrics = client.fit(start, {})
        changed = any((a != b).any() for a, b in zip(start, new_params))
        print(f"Selftest OK: {n} examples, weights changed: {changed}, metrics: {metrics}")
        return

    fl.client.start_client(
    server_address=args.server,
    client=client.to_client(),
    insecure=True,
)


if __name__ == "__main__":
    main()