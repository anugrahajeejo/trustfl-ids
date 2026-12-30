"""Shared configuration for TrustFL-IDS unified experiments and storage."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CERTS_DIR = ROOT / "certs"
RESULTS_TRUSTFL = ROOT / "results" / "trustfl"
MODELS_TRUSTFL = ROOT / "models" / "trustfl"

TLS_CA_CERT = CERTS_DIR / "ca.crt"
TLS_SERVER_CERT = CERTS_DIR / "server.crt"
TLS_SERVER_KEY = CERTS_DIR / "server.key"

# Default Differential Privacy parameters
DEFAULT_DP_NOISE_MULTIPLIER = 0.8
DEFAULT_DP_MAX_GRAD_NORM = 1.0
DEFAULT_DP_DELTA = 1e-5

# Default Reputation & Isolation parameters
DEFAULT_EMA_ALPHA = 0.30          # new_trust = (1 - alpha) * old + alpha * current
DEFAULT_TRUST_THRESHOLD = 0.55    # isolate if smoothed trust < threshold
DEFAULT_TRUST_DROP_DELTA = 0.20   # isolate if single-round drop >= delta from peer median
DEFAULT_PEER_GAP_DELTA = 0.18     # isolate if trust lags peer median by >= gap
DEFAULT_MIN_ACTIVE_CLIENTS = 1

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "trustfl_ids")

DATASET_SPECS = {
    "nslkdd": {
        "display_name": "NSL-KDD",
        "input_features": 122,
        "batch_size": 256,
        "processed_dir": ROOT / "data" / "processed",
        "train_file": "train.npz",
        "trust_train_file": "train.npz",
        "test_file": "test.npz",
    },
    "cicids2017": {
        "display_name": "CIC-IDS2017",
        "input_features": 69,
        "batch_size": 512,
        "processed_dir": ROOT / "data" / "cicids2017" / "processed",
        "train_file": "train.npz",
        "trust_train_file": "train_trust.npz",
        "test_file": "test.npz",
    },
    "unsw_nb15": {
        "display_name": "UNSW-NB15",
        "input_features": 194,
        "batch_size": 256,
        "processed_dir": ROOT / "data" / "unsw_nb15" / "processed",
        "train_file": "train.npz",
        "trust_train_file": "train_trust.npz",
        "test_file": "test.npz",
    },
}


def load_server_tls_certificates():
    """Return (ca_cert, server_cert, server_key) bytes for Flower start_server."""
    if not (TLS_CA_CERT.exists() and TLS_SERVER_CERT.exists() and TLS_SERVER_KEY.exists()):
        from generate_tls_certs import generate_certificates
        generate_certificates()
    return (
        TLS_CA_CERT.read_bytes(),
        TLS_SERVER_CERT.read_bytes(),
        TLS_SERVER_KEY.read_bytes(),
    )


def load_client_ca_certificate() -> bytes:
    if not TLS_CA_CERT.exists():
        raise FileNotFoundError(
            f"TLS CA certificate not found at {TLS_CA_CERT}. Run src/generate_tls_certs.py first."
        )
    return TLS_CA_CERT.read_bytes()


def try_log_to_mongo(collection_name: str, document: dict) -> bool:
    """Best-effort MongoDB persistence without failing offline runs."""
    try:
        from pymongo import MongoClient  # type: ignore

        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        db = client[MONGO_DB_NAME]
        db[collection_name].insert_one(dict(document))
        client.close()
        return True
    except Exception:
        return False
