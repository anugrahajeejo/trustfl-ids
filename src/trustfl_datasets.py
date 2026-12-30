"""Unified dataset loading and Dirichlet Non-IID partitioning for all 3 IDS datasets."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from secure_fl_config import DATASET_SPECS

NUM_CLIENTS = 3
DIRICHLET_ALPHA = 0.5


def _dirichlet_non_iid(y: np.ndarray, num_clients: int = NUM_CLIENTS, alpha: float = DIRICHLET_ALPHA, seed: int = 42):
    rng = np.random.default_rng(seed)
    partitions = [[] for _ in range(num_clients)]
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(np.full(num_clients, alpha))
        while np.any(props * len(idx) < 5):
            props = rng.dirichlet(np.full(num_clients, alpha))
        splits = (np.cumsum(props)[:-1] * len(idx)).astype(int)
        for cid, chunk in enumerate(np.split(idx, splits)):
            partitions[cid].extend(chunk.tolist())
    return [np.array(sorted(p), dtype=np.int64) for p in partitions]


def ensure_partition_file(dataset: str, partition: str, for_trust: bool = True) -> Path:
    spec = DATASET_SPECS[dataset]
    data_dir = spec["processed_dir"]
    if dataset == "nslkdd":
        path = data_dir / f"partition_{partition}.npz"
        if path.exists():
            return path
        raise FileNotFoundError(f"Missing NSL-KDD partition: {path}")

    prefix = "trust_partition" if for_trust else "partition"
    path = data_dir / f"{prefix}_{partition}.npz"
    if path.exists():
        return path

    # Auto-create missing Non-IID partition (e.g., UNSW-NB15 trust_partition_non_iid.npz)
    train_file = spec["trust_train_file"] if for_trust else spec["train_file"]
    with np.load(data_dir / train_file) as data:
        y = data["y"].astype(np.int64).reshape(-1)
    parts = _dirichlet_non_iid(y, num_clients=NUM_CLIENTS, alpha=DIRICHLET_ALPHA, seed=42)
    np.savez(path, **{f"client_{i}": parts[i] for i in range(NUM_CLIENTS)})
    return path


def _read_client_indices(part_path: Path, client_id: int) -> np.ndarray:
    with np.load(part_path, allow_pickle=True) as p:
        key = f"client_{client_id}"
        if key in p.files:
            return np.asarray(p[key], dtype=np.int64).copy()
        if "client_indices" in p.files:
            return np.asarray(p["client_indices"][client_id], dtype=np.int64).copy()
    raise KeyError(f"Client {client_id} indices not found in {part_path}")


def load_client_loader(
    dataset: str,
    client_id: int,
    partition: str = "iid",
    batch_size: int | None = None,
    for_trust: bool = True,
    max_samples: int | None = None,
    seed: int = 42,
):
    spec = DATASET_SPECS[dataset]
    data_dir = spec["processed_dir"]
    bs = batch_size or spec["batch_size"]
    train_file = spec["trust_train_file"] if for_trust else spec["train_file"]
    part_path = ensure_partition_file(dataset, partition, for_trust=for_trust)
    rows = _read_client_indices(part_path, client_id)

    if max_samples is not None and len(rows) > max_samples:
        rng = np.random.default_rng(seed + client_id)
        rows = np.sort(rng.choice(rows, size=max_samples, replace=False))

    with np.load(data_dir / train_file) as data:
        X = torch.from_numpy(data["X"][rows].astype(np.float32, copy=True))
        y = torch.from_numpy(data["y"][rows].astype(np.float32, copy=True).reshape(-1))

    generator = torch.Generator().manual_seed(seed + client_id)
    loader = DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=True, generator=generator)
    return loader, len(rows)


def load_validation_data(dataset: str, max_samples: int = 20000, seed: int = 42):
    spec = DATASET_SPECS[dataset]
    data_dir = spec["processed_dir"]
    if dataset == "nslkdd":
        with np.load(data_dir / "validation_indices.npz") as d:
            idx = d["indices"].copy()
        with np.load(data_dir / "train.npz") as d:
            X = d["X"][idx].astype(np.float32, copy=True)
            y = d["y"][idx].astype(np.float32, copy=True).reshape(-1)
    else:
        with np.load(data_dir / "validation.npz") as d:
            X = d["X"].astype(np.float32, copy=True)
            y = d["y"].astype(np.float32, copy=True).reshape(-1)

    if max_samples and len(y) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=max_samples, replace=False)
        X, y = X[idx], y[idx]

    return torch.from_numpy(X), torch.from_numpy(y)


def load_test_data(dataset: str):
    spec = DATASET_SPECS[dataset]
    with np.load(spec["processed_dir"] / spec["test_file"]) as d:
        X = torch.from_numpy(d["X"].astype(np.float32, copy=True))
        y = torch.from_numpy(d["y"].astype(np.int64, copy=True).reshape(-1))
    return X, y
