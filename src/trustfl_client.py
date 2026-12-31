"""Unified TrustFL-IDS Flower Client: supports NSL-KDD, CIC-IDS2017, UNSW-NB15,
IID/Non-IID, Opacus Differential Privacy, TLS/SSL gRPC, and poisoning attacks."""

import argparse
import random
import warnings

import flwr as fl
import numpy as np
import torch
from torch import nn

from fl_common import get_parameters, set_parameters
from model import IDSNet
from secure_fl_config import (
    DATASET_SPECS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_MAX_GRAD_NORM,
    DEFAULT_DP_NOISE_MULTIPLIER,
    load_client_ca_certificate,
)
from trustfl_datasets import load_client_loader

warnings.filterwarnings("ignore", category=UserWarning, module="opacus")


class UnifiedTrustFLClient(fl.client.NumPyClient):
    def __init__(
        self,
        dataset: str,
        client_id: int,
        partition: str = "iid",
        attack: str = "none",
        attack_start_round: int = 1,
        poison_scale: float = 5.0,
        noise_std: float = 1.5,
        local_epochs: int = 1,
        lr: float = 1e-3,
        use_dp: bool = False,
        noise_multiplier: float = DEFAULT_DP_NOISE_MULTIPLIER,
        max_grad_norm: float = DEFAULT_DP_MAX_GRAD_NORM,
        delta: float = DEFAULT_DP_DELTA,
        max_samples: int | None = None,
        seed: int = 42,
    ):
        random.seed(seed + client_id)
        np.random.seed(seed + client_id)
        torch.manual_seed(seed + client_id)

        self.dataset = dataset
        self.client_id = client_id
        self.partition = partition
        self.attack = attack
        self.attack_start_round = attack_start_round
        self.poison_scale = poison_scale
        self.noise_std = noise_std
        self.local_epochs = local_epochs
        self.lr = lr
        self.use_dp = use_dp
        self.delta = delta
        self.input_features = DATASET_SPECS[dataset]["input_features"]

        self.model = IDSNet(input_features=self.input_features)
        self.loader, self.num_examples = load_client_loader(
            dataset=dataset,
            client_id=client_id,
            partition=partition,
            for_trust=True,
            max_samples=max_samples,
            seed=seed,
        )

        self.privacy_engine = None
        self.private_model = None
        self.optimizer = None
        self.private_loader = None

        if self.use_dp:
            from opacus import PrivacyEngine

            self.privacy_engine = PrivacyEngine(accountant="rdp")
            base_opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
            self.private_model, self.optimizer, self.private_loader = (
                self.privacy_engine.make_private(
                    module=self.model,
                    optimizer=base_opt,
                    data_loader=self.loader,
                    noise_multiplier=noise_multiplier,
                    max_grad_norm=max_grad_norm,
                )
            )

    def _sync_from_global(self, parameters):
        if self.use_dp:
            set_parameters(self.private_model._module, parameters)
        else:
            set_parameters(self.model, parameters)

    def _current_parameters(self):
        if self.use_dp:
            return get_parameters(self.private_model._module)
        return get_parameters(self.model)

    def get_parameters(self, config):
        return self._current_parameters()

    def _train_standard(self, flip_labels: bool):
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        total_loss, total_items = 0.0, 0
        self.model.train()
        for _ in range(self.local_epochs):
            for X_batch, y_batch in self.loader:
                if flip_labels:
                    y_batch = 1.0 - y_batch
                optimizer.zero_grad()
                loss = loss_fn(self.model(X_batch), y_batch)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(y_batch)
                total_items += len(y_batch)
        return total_loss / max(total_items, 1)

    def _train_dp(self, flip_labels: bool):
        loss_fn = nn.BCEWithLogitsLoss()
        total_loss, total_items = 0.0, 0
        self.private_model.train()
        for _ in range(self.local_epochs):
            for X_batch, y_batch in self.private_loader:
                if flip_labels:
                    y_batch = 1.0 - y_batch
                self.optimizer.zero_grad()
                loss = loss_fn(self.private_model(X_batch), y_batch)
                loss.backward()
                self.optimizer.step()
                total_loss += float(loss.item()) * len(y_batch)
                total_items += len(y_batch)
        return total_loss / max(total_items, 1)

    def fit(self, parameters, config):
        server_round = int(config.get("server_round", 1))
        attack_active = self.attack != "none" and server_round >= self.attack_start_round
        flip_labels = attack_active and self.attack == "label_flip"

        self._sync_from_global(parameters)
        if self.use_dp:
            train_loss = self._train_dp(flip_labels=flip_labels)
            epsilon = float(self.privacy_engine.get_epsilon(delta=self.delta))
        else:
            train_loss = self._train_standard(flip_labels=flip_labels)
            epsilon = 0.0

        updated = self._current_parameters()

        if attack_active and self.attack == "noise_poison":
            rng = torch.Generator().manual_seed(1000 + server_round * 17 + self.client_id)
            updated = [
                arr + torch.randn(arr.shape, generator=rng).numpy().astype(arr.dtype) * self.noise_std
                for arr in updated
            ]
        elif attack_active and self.attack == "scaling_attack":
            updated = [
                base + (arr - base) * (-self.poison_scale)
                for base, arr in zip(parameters, updated)
            ]

        metrics = {
            "client_id": int(self.client_id),
            "train_loss": float(train_loss),
            "epsilon_cumulative_rdp": float(epsilon),
            "delta": float(self.delta),
            "dp_enabled": bool(self.use_dp),
            "attack_active": bool(attack_active),
            "attack_type": self.attack if attack_active else "none",
        }
        return updated, self.num_examples, metrics

    def evaluate(self, parameters, config):
        return 0.0, self.num_examples, {}


def main():
    parser = argparse.ArgumentParser(description="Unified TrustFL-IDS Flower client")
    parser.add_argument("--dataset", choices=list(DATASET_SPECS.keys()), required=True)
    parser.add_argument("--client-id", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--server-address", default="127.0.0.1:8085")
    parser.add_argument(
        "--attack",
        choices=["none", "label_flip", "noise_poison", "scaling_attack"],
        default="none",
    )
    parser.add_argument("--attack-start-round", type=int, default=1)
    parser.add_argument("--poison-scale", type=float, default=5.0)
    parser.add_argument("--noise-std", type=float, default=1.5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dp", action="store_true")
    parser.add_argument("--noise-multiplier", type=float, default=DEFAULT_DP_NOISE_MULTIPLIER)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_DP_MAX_GRAD_NORM)
    parser.add_argument("--delta", type=float, default=DEFAULT_DP_DELTA)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tls", action="store_true")
    args = parser.parse_args()

    client = UnifiedTrustFLClient(
        dataset=args.dataset,
        client_id=args.client_id,
        partition=args.partition,
        attack=args.attack,
        attack_start_round=args.attack_start_round,
        poison_scale=args.poison_scale,
        noise_std=args.noise_std,
        local_epochs=args.local_epochs,
        lr=args.lr,
        use_dp=args.dp,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        delta=args.delta,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    root_certs = load_client_ca_certificate() if args.tls else None
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
        root_certificates=root_certs,
    )


if __name__ == "__main__":
    main()
