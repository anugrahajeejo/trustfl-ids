"""Unified TrustFL-IDS Flower Server:
- FedAvg, Reputation-Weighted Aggregation, and Explicit Malicious Client Isolation
- Differential Privacy budget aggregation (RDP epsilon/delta)
- Optional TLS/SSL encrypted gRPC channel
- Structured alert generation & optional MongoDB persistence
- Held-out test evaluation immediately after training
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch

from fl_common import get_parameters, set_parameters
from model import IDSNet
from secure_fl_config import (
    DATASET_SPECS,
    DEFAULT_DP_DELTA,
    DEFAULT_EMA_ALPHA,
    DEFAULT_MIN_ACTIVE_CLIENTS,
    DEFAULT_PEER_GAP_DELTA,
    DEFAULT_TRUST_THRESHOLD,
    MODELS_TRUSTFL,
    RESULTS_TRUSTFL,
    load_server_tls_certificates,
    try_log_to_mongo,
)
from trustfl_datasets import NUM_CLIENTS, load_test_data, load_validation_data


def _evaluate_binary(model: IDSNet, X: torch.Tensor, y: np.ndarray, batch_size: int = 4096) -> dict:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            logits = model(X[start : start + batch_size])
            probs = torch.sigmoid(logits)
            preds.extend((probs >= 0.5).int().cpu().numpy().tolist())
    y_pred = np.asarray(preds, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=[0, 1]).tolist(),
    }


def _layer_cosine_similarity(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    va = np.concatenate([x.reshape(-1) for x in a]).astype(np.float64)
    vb = np.concatenate([x.reshape(-1) for x in b]).astype(np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


class UnifiedTrustFLStrategy(FedAvg):
    def __init__(
        self,
        dataset: str,
        experiment: str,
        defense: str,
        X_val: torch.Tensor,
        y_val: np.ndarray,
        trust_threshold: float = DEFAULT_TRUST_THRESHOLD,
        peer_gap_delta: float = DEFAULT_PEER_GAP_DELTA,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        dp_enabled: bool = False,
        tls_enabled: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.dataset = dataset
        self.input_features = DATASET_SPECS[dataset]["input_features"]
        self.experiment = experiment
        self.defense = defense
        self.X_val = X_val
        self.y_val = y_val
        self.trust_threshold = trust_threshold
        self.peer_gap_delta = peer_gap_delta
        self.ema_alpha = ema_alpha
        self.dp_enabled = dp_enabled
        self.tls_enabled = tls_enabled

        self.previous_trust: dict[int, float] = {i: 1.0 for i in range(NUM_CLIENTS)}
        self.quarantined: set[int] = set()
        self.round_history: list[dict] = []
        self.alerts: list[dict] = []
        self.final_parameters = None

    def _emit_alert(self, severity: str, title: str, message: str, server_round: int, client_id: int | None, metadata: dict):
        alert = {
            "alert_id": f"{self.experiment}-r{server_round}-c{client_id if client_id is not None else 'all'}-{len(self.alerts)+1}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "federated_trust_engine",
            "category": "malicious_client",
            "severity": severity,
            "experiment": self.experiment,
            "dataset": self.dataset,
            "round": int(server_round),
            "client_id": client_id,
            "title": title,
            "message": message,
            "metadata": metadata,
            "acknowledged": False,
        }
        self.alerts.append(alert)
        try_log_to_mongo("alerts", alert)

    def aggregate_fit(self, server_round, results, failures):
        if failures or not results:
            raise RuntimeError(f"Round {server_round} failed: {len(failures)} failures, {len(results)} results")

        prev_global = (
            parameters_to_ndarrays(self.final_parameters)
            if self.final_parameters is not None
            else None
        )

        # Evaluate each client update on server-side validation set
        evaluated = []
        for _, fit_res in results:
            cid = int(fit_res.metrics["client_id"])
            arrays = parameters_to_ndarrays(fit_res.parameters)
            model = IDSNet(input_features=self.input_features)
            set_parameters(model, arrays)
            val_metrics = _evaluate_binary(model, self.X_val, self.y_val)
            raw_trust = 0.5 * val_metrics["f1_score"] + 0.5 * val_metrics["recall"]
            # Handle NaN/Inf poisoned updates defensively
            if not np.isfinite(raw_trust) or any(not np.all(np.isfinite(a)) for a in arrays):
                raw_trust = 0.0
                val_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}

            prev_trust = self.previous_trust.get(cid, 1.0)
            smoothed_trust = (1.0 - self.ema_alpha) * prev_trust + self.ema_alpha * raw_trust
            self.previous_trust[cid] = float(smoothed_trust)

            update_norm = 0.0
            cos_sim = 1.0
            if prev_global is not None and all(np.all(np.isfinite(a)) for a in arrays):
                deltas = [a - b for a, b in zip(arrays, prev_global)]
                flat = np.concatenate([d.reshape(-1) for d in deltas]).astype(np.float64)
                update_norm = float(np.linalg.norm(flat))
                # compare against median later if desired; here keep raw norm
                cos_sim = _layer_cosine_similarity(arrays, prev_global)

            evaluated.append(
                {
                    "client_id": cid,
                    "arrays": arrays,
                    "num_examples": int(fit_res.num_examples),
                    "train_loss": float(fit_res.metrics.get("train_loss", 0.0)),
                    "epsilon": float(fit_res.metrics.get("epsilon_cumulative_rdp", 0.0)),
                    "val_accuracy": val_metrics["accuracy"],
                    "val_precision": val_metrics["precision"],
                    "val_f1": val_metrics["f1_score"],
                    "val_recall": val_metrics["recall"],
                    "raw_trust": float(raw_trust),
                    "smoothed_trust": float(smoothed_trust),
                    "update_norm": float(update_norm),
                    "cosine_to_global": float(cos_sim),
                    "isolated": False,
                    "isolation_reason": None,
                }
            )

        # Peer median analysis for anomaly detection
        median_trust = float(np.median([c["raw_trust"] for c in evaluated]))
        median_norm = float(np.median([c["update_norm"] for c in evaluated if c["update_norm"] > 0] or [1.0]))

        # Malicious client isolation logic
        if self.defense == "trust_isolate":
            for c in evaluated:
                cid = c["client_id"]
                reasons = []
                if cid in self.quarantined:
                    reasons.append("previously_quarantined")
                if c["raw_trust"] < self.trust_threshold and c["smoothed_trust"] < (self.trust_threshold + 0.15):
                    reasons.append(f"low_trust({c['raw_trust']:.3f}<{self.trust_threshold:.2f})")
                elif (median_trust - c["raw_trust"]) >= self.peer_gap_delta and c["raw_trust"] < 0.60:
                    reasons.append(f"peer_gap({median_trust - c['raw_trust']:.3f}>={self.peer_gap_delta:.2f})")
                if prev_global is not None and c["update_norm"] > max(4.0 * median_norm, 25.0):
                    reasons.append(f"norm_spike({c['update_norm']:.2f}>{4.0 * median_norm:.2f})")
                if c["cosine_to_global"] < 0.25 and c["raw_trust"] < 0.65 and prev_global is not None:
                    reasons.append(f"direction_anomaly(cos={c['cosine_to_global']:.2f})")

                if reasons:
                    newly_isolated = cid not in self.quarantined
                    self.quarantined.add(cid)
                    c["isolated"] = True
                    c["isolation_reason"] = "; ".join(reasons)
                    if newly_isolated:
                        self._emit_alert(
                            severity="critical",
                            title=f"Client {cid} Isolated (Round {server_round})",
                            message=(
                                f"Participant client_{cid} on {self.dataset.upper()} was flagged and quarantined "
                                f"with trust={c['raw_trust']:.3f} (smoothed={c['smoothed_trust']:.3f}). "
                                f"Reason: {c['isolation_reason']}."
                            ),
                            server_round=server_round,
                            client_id=cid,
                            metadata={
                                "raw_trust": c["raw_trust"],
                                "smoothed_trust": c["smoothed_trust"],
                                "peer_median_trust": median_trust,
                                "update_norm": c["update_norm"],
                                "reason": c["isolation_reason"],
                            },
                        )

            # Safety guard: ensure at least DEFAULT_MIN_ACTIVE_CLIENTS contribute
            active = [c for c in evaluated if not c["isolated"]]
            if len(active) < DEFAULT_MIN_ACTIVE_CLIENTS:
                best = max(evaluated, key=lambda x: x["raw_trust"])
                best["isolated"] = False
                best["isolation_reason"] = "retained_as_best_fallback"

        elif self.defense == "trust_weight":
            # Alert on low trust without excluding
            for c in evaluated:
                if c["raw_trust"] < self.trust_threshold or (median_trust - c["raw_trust"]) >= self.peer_gap_delta:
                    if not any(a["client_id"] == c["client_id"] and a["round"] == server_round for a in self.alerts):
                        self._emit_alert(
                            severity="warning",
                            title=f"Low-Trust Update Detected from Client {c['client_id']}",
                            message=(
                                f"Participant client_{c['client_id']} scored raw_trust={c['raw_trust']:.3f} "
                                f"vs peer median {median_trust:.3f} (down-weighted, not isolated)."
                            ),
                            server_round=server_round,
                            client_id=c["client_id"],
                            metadata={"raw_trust": c["raw_trust"], "peer_median_trust": median_trust},
                        )

        # Compute aggregation weights
        raw_weights = []
        for c in evaluated:
            if c["isolated"]:
                raw_weights.append(0.0)
            elif self.defense == "fedavg":
                raw_weights.append(float(c["num_examples"]))
            else:
                raw_weights.append(max(c["smoothed_trust"], 1e-6) * float(c["num_examples"]))

        total_w = float(sum(raw_weights))
        if total_w <= 0:
            raw_weights = [1.0 for _ in evaluated]
            total_w = float(sum(raw_weights))

        norm_weights = [w / total_w for w in raw_weights]
        for c, w in zip(evaluated, norm_weights):
            c["weight"] = float(w)

        # Weighted aggregation
        num_layers = len(evaluated[0]["arrays"])
        agg_arrays = [
            sum(w * c["arrays"][layer_idx] for w, c in zip(norm_weights, evaluated)).astype(np.float32)
            for layer_idx in range(num_layers)
        ]
        self.final_parameters = ndarrays_to_parameters(agg_arrays)

        # Global model validation score after aggregation
        global_model = IDSNet(input_features=self.input_features)
        set_parameters(global_model, agg_arrays)
        global_val = _evaluate_binary(global_model, self.X_val, self.y_val)
        max_eps = max(c["epsilon"] for c in evaluated)

        round_record = {
            "round": int(server_round),
            "peer_median_trust": float(median_trust),
            "global_val_accuracy": global_val["accuracy"],
            "global_val_f1": global_val["f1_score"],
            "global_val_recall": global_val["recall"],
            "max_client_epsilon_rdp": float(max_eps),
            "isolated_clients": [c["client_id"] for c in evaluated if c["isolated"]],
            "clients": [
                {k: v for k, v in c.items() if k != "arrays"}
                for c in sorted(evaluated, key=lambda x: x["client_id"])
            ],
        }
        self.round_history.append(round_record)
        print(
            f"[Round {server_round:02d}] global_f1={global_val['f1_score']:.4f} "
            f"isolated={round_record['isolated_clients']} "
            + (f"eps={max_eps:.2f} " if self.dp_enabled else "")
            + " ".join(
                f"c{c['client_id']}(trust={c['raw_trust']:.3f},w={c['weight']:.2f})"
                for c in sorted(evaluated, key=lambda x: x["client_id"])
            ),
            flush=True,
        )
        return self.final_parameters, {
            "global_val_f1": float(global_val["f1_score"]),
            "max_client_epsilon_rdp": float(max_eps),
            "num_isolated": float(len(round_record["isolated_clients"])),
        }


def main():
    parser = argparse.ArgumentParser(description="Unified TrustFL-IDS Flower server")
    parser.add_argument("--dataset", choices=list(DATASET_SPECS.keys()), required=True)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--defense", choices=["fedavg", "trust_weight", "trust_isolate"], default="trust_isolate")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--server-address", default="127.0.0.1:8085")
    parser.add_argument("--trust-threshold", type=float, default=DEFAULT_TRUST_THRESHOLD)
    parser.add_argument("--peer-gap-delta", type=float, default=DEFAULT_PEER_GAP_DELTA)
    parser.add_argument("--dp", action="store_true")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--val-samples", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_TRUSTFL)
    parser.add_argument("--models-dir", type=Path, default=MODELS_TRUSTFL)
    args = parser.parse_args()

    models_dir = args.models_dir.resolve()
    results_dir = args.results_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_val, y_val_t = load_validation_data(args.dataset, max_samples=args.val_samples, seed=args.seed)
    y_val = y_val_t.int().cpu().numpy()

    torch.manual_seed(args.seed)
    init_model = IDSNet(input_features=DATASET_SPECS[args.dataset]["input_features"])
    init_params = ndarrays_to_parameters(get_parameters(init_model))

    strategy = UnifiedTrustFLStrategy(
        dataset=args.dataset,
        experiment=args.experiment,
        defense=args.defense,
        X_val=X_val,
        y_val=y_val,
        trust_threshold=args.trust_threshold,
        peer_gap_delta=args.peer_gap_delta,
        dp_enabled=args.dp,
        tls_enabled=args.tls,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=0,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=init_params,
        on_fit_config_fn=lambda server_round: {"server_round": server_round},
    )

    certs = load_server_tls_certificates() if args.tls else None
    print(
        f"Starting TrustFL server | exp={args.experiment} dataset={args.dataset} "
        f"partition={args.partition} defense={args.defense} dp={args.dp} tls={args.tls} rounds={args.rounds}",
        flush=True,
    )

    fl.server.start_server(
        server_address=args.server_address,
        config=ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        certificates=certs,
    )

    # Save model & evaluate on held-out test set
    final_model = IDSNet(input_features=DATASET_SPECS[args.dataset]["input_features"])
    final_arrays = parameters_to_ndarrays(strategy.final_parameters)
    set_parameters(final_model, final_arrays)
    model_path = models_dir / f"{args.experiment}.pt"
    torch.save(final_model.state_dict(), model_path)

    X_test, y_test_t = load_test_data(args.dataset)
    test_metrics = _evaluate_binary(final_model, X_test, y_test_t.numpy())

    final_epsilon = max((r["max_client_epsilon_rdp"] for r in strategy.round_history), default=0.0)
    summary = {
        "experiment": args.experiment,
        "dataset": args.dataset,
        "dataset_display": DATASET_SPECS[args.dataset]["display_name"],
        "partition": args.partition,
        "defense": args.defense,
        "rounds": args.rounds,
        "num_clients": NUM_CLIENTS,
        "dp_enabled": args.dp,
        "dp_epsilon_rdp": float(final_epsilon),
        "dp_delta": float(DEFAULT_DP_DELTA) if args.dp else None,
        "tls_enabled": args.tls,
        "trust_threshold": args.trust_threshold,
        "peer_gap_delta": args.peer_gap_delta,
        "quarantined_clients": sorted(strategy.quarantined),
        "num_alerts": len(strategy.alerts),
        "test_records": int(len(y_test_t)),
        "test_metrics": test_metrics,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path.relative_to(MODELS_TRUSTFL.parents[1])),
    }

    history_doc = {
        "summary": summary,
        "rounds": strategy.round_history,
        "alerts": strategy.alerts,
    }

    out_path = results_dir / f"{args.experiment}.json"
    out_path.write_text(json.dumps(history_doc, indent=2), encoding="utf-8")
    try_log_to_mongo("experiments", summary)

    print(
        f"DONE {args.experiment}: acc={test_metrics['accuracy']:.4f} f1={test_metrics['f1_score']:.4f} "
        f"recall={test_metrics['recall']:.4f} quarantined={sorted(strategy.quarantined)} "
        f"alerts={len(strategy.alerts)} saved={out_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
