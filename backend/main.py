
"""FastAPI Backend for TrustFL-IDS:
- Unified experiment & proposal compliance API (NSL-KDD, CIC-IDS2017, UNSW-NB15)
- Live Multi-Threat inference (Multi-class IDS, Phishing URL, Malware)
- Real-Time Alert Feed via WebSocket (/ws/alerts) + MongoDB/JSON persistence
- Threat Intelligence Report export (JSON & HTML)
- TLS Certificate & Security Posture inspection
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

from cryptography import x509
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .inference import predict_intrusion, predict_malware, predict_url
from phishing_detector import get_active_model_info
from .reports import build_html_report, build_json_report
from .storage import (
    backend_status,
    clear_collection,
    insert_document,
    list_documents,
    seed_alerts_from_trustfl,
    update_alert_ack,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CERTS = ROOT / "certs"
DP_VENV_PYTHON = Path(r"C:\Users\admin\Desktop\trustfl-ids-dp-venv\Scripts\python.exe")

app = FastAPI(
    title="TrustFL-IDS API",
    description="AI-Based Privacy-Preserving Federated Intrusion Detection System with Reputation-Based Trust Aggregation",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, message: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)

        for ws in dead:
            self.disconnect(ws)


ws_manager = ConnectionManager()


@app.on_event("startup")
def on_startup():
    seed_alerts_from_trustfl()


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_tls_info() -> dict:
    cert_path = CERTS / "server.crt"
    ca_path = CERTS / "ca.crt"

    if not cert_path.exists():
        return {
            "tls_cert_present": False,
            "note": "Run src/generate_tls_certs.py to generate TLS certs.",
        }

    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())

        try:
            san_ext = cert.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value
            sans = [str(v.value) for v in san_ext]
        except Exception:
            sans = []

        return {
            "tls_cert_present": True,
            "ca_cert_present": ca_path.exists(),
            "subject": cert.subject.rfc4514_string(),
            "issuer": cert.issuer.rfc4514_string(),
            "valid_from": cert.not_valid_before_utc.isoformat(),
            "valid_until": cert.not_valid_after_utc.isoformat(),
            "key_size_bits": cert.public_key().key_size,
            "subject_alt_names": sans,
            "protocol": "gRPC over TLS 1.2/1.3",
        }

    except Exception as exc:
        return {
            "tls_cert_present": False,
            "error": str(exc),
        }


def _compute_fpr(confusion_matrix: Any) -> float | None:
    if (
        not isinstance(confusion_matrix, list)
        or len(confusion_matrix) != 2
        or not isinstance(confusion_matrix[0], list)
        or len(confusion_matrix[0]) < 2
    ):
        return None
    tn, fp = confusion_matrix[0][0], confusion_matrix[0][1]
    denom = tn + fp
    if not isinstance(tn, (int, float)) or not isinstance(fp, (int, float)) or denom <= 0:
        return None
    return float(fp / denom)


def _normalize_trustfl_summary(data: dict, path: Path) -> dict | None:
    if not isinstance(data, dict) or "summary" not in data or not isinstance(data["summary"], dict):
        return None
    s = dict(data["summary"])
    if "test_metrics" not in s or not isinstance(s["test_metrics"], dict):
        return None
    tm = dict(s["test_metrics"])
    tm["fpr"] = _compute_fpr(tm.get("confusion_matrix"))
    s["test_metrics"] = tm

    rel = path.relative_to(ROOT).as_posix()
    s["source_file"] = rel
    s["group"] = "validation" if "/validation/" in rel else "trustfl_v2"
    s["task_type"] = "binary"
    s["averaging"] = "binary"
    s["model_type"] = "federated_mlp"

    # Extract per-round epsilon curve from saved rounds if available
    rounds = data.get("rounds") or []
    s["epsilon_curve"] = [
        {
            "round": int(r.get("round", idx + 1)),
            "epsilon": float(r["max_client_epsilon_rdp"]) if isinstance(r.get("max_client_epsilon_rdp"), (int, float)) else None,
            "global_val_f1": float(r["global_val_f1"]) if isinstance(r.get("global_val_f1"), (int, float)) else None,
        }
        for idx, r in enumerate(rounds)
        if isinstance(r, dict)
    ]

    # Expose DP & run-config metadata strictly from saved data (None when absent)
    s["dp_noise_multiplier"] = s.get("dp_noise_multiplier", s.get("noise_multiplier"))
    s["dp_max_grad_norm"] = s.get("dp_max_grad_norm", s.get("max_grad_norm"))
    s["dp_accountant"] = s.get("dp_accountant", s.get("privacy_accountant"))
    s["dp_accountant_inferred"] = (
        "RDP (implied by dp_epsilon_rdp)"
        if s.get("dp_enabled") and not s["dp_accountant"] and s.get("dp_epsilon_rdp") is not None
        else None
    )
    s["seed"] = s.get("seed")
    s["attack"] = s.get("attack")
    s["poison_client"] = s.get("poison_client")
    s["attack_start_round"] = s.get("attack_start_round")
    return s


def _collect_trustfl_paths() -> list[Path]:
    tfl_dir = RESULTS / "trustfl"
    if not tfl_dir.exists():
        return []
    return sorted(tfl_dir.rglob("*.json"))


def _canonical_dataset_key(name: str) -> str:
    k = str(name or "").lower().replace("-", "_").strip()
    if k == "nsl_kdd":
        return "nslkdd"
    if k == "cic_ids2017":
        return "cicids2017"
    if k == "unswnb15":
        return "unsw_nb15"
    return k


def _collect_all_experiments() -> list[dict]:
    items: list[dict] = []

    # 1. Unified TrustFL runs (top-level + validation subfolders; skips non-run summary files)
    for path in _collect_trustfl_paths():
        data = _load_json(path)
        norm = _normalize_trustfl_summary(data, path) if data else None
        if norm:
            items.append(norm)

    # 2. Legacy baseline/federated/DP/trust runs
    legacy_specs = [
        (
            "nslkdd_centralized_mlp",
            "NSL-KDD",
            "iid",
            "centralized",
            False,
            "mlp_centralised_metrics.json",
        ),
        (
            "nslkdd_fedavg_iid",
            "NSL-KDD",
            "iid",
            "fedavg",
            False,
            "federated_iid_metrics.json",
        ),
        (
            "nslkdd_dp_fedavg_iid",
            "NSL-KDD",
            "iid",
            "fedavg",
            True,
            "federated_dp_iid_metrics.json",
        ),
        (
            "nslkdd_threshold_tuned_iid",
            "NSL-KDD",
            "iid",
            "fedavg_threshold",
            False,
            "federated_iid_threshold_test_metrics.json",
        ),
        (
            "unsw_centralized_mlp",
            "UNSW-NB15",
            "iid",
            "centralized",
            False,
            "unsw_centralized_metrics.json",
        ),
        (
            "unsw_fedavg_iid",
            "UNSW-NB15",
            "iid",
            "fedavg",
            False,
            "unsw_federated_metrics.json",
        ),
        (
            "unsw_trust_honest_iid",
            "UNSW-NB15",
            "iid",
            "trust_weight",
            False,
            "unsw_trust_honest_iid_metrics.json",
        ),
        (
            "unsw_trust_poison_iid",
            "UNSW-NB15",
            "iid",
            "trust_weight",
            False,
            "unsw_trust_poison_iid_metrics.json",
        ),
    ]

    for exp_id, ds_name, part, defense, dp, fname in legacy_specs:
        d = _load_json(RESULTS / fname)

        if not d:
            continue

        m = d.get("metrics", d)

        items.append(
            {
                "experiment": exp_id,
                "group": "legacy",
                "source_file": f"results/{fname}",
                "dataset": _canonical_dataset_key(ds_name),
                "dataset_display": ds_name,
                "partition": part,
                "defense": defense,
                "task_type": "binary",
                "averaging": "binary",
                "model_type": "centralized_mlp" if defense == "centralized" else "federated_mlp",
                "dp_enabled": dp,
                "dp_epsilon_rdp": None,
                "dp_delta": None,
                "dp_noise_multiplier": None,
                "dp_max_grad_norm": None,
                "dp_accountant": None,
                "tls_enabled": False,
                "quarantined_clients": [],
                "num_alerts": 0,
                "test_metrics": {
                    "accuracy": float(m.get("accuracy", 0.0)),
                    "precision": float(m.get("precision", 0.0)),
                    "recall": float(m.get("recall", 0.0)),
                    "f1_score": float(m.get("f1_score", 0.0)),
                    "confusion_matrix": m.get("confusion_matrix", [[0, 0], [0, 0]]),
                    "fpr": _compute_fpr(m.get("confusion_matrix")),
                },
            }
        )

    cic_specs = [
        (
            "cic_centralized_rf",
            "iid",
            "centralized",
            "centralized_baseline_metrics.json",
        ),
        (
            "cic_fedavg_iid",
            "iid",
            "fedavg",
            "fedavg_iid_metrics.json",
        ),
        (
            "cic_fedavg_non_iid",
            "non_iid",
            "fedavg",
            "fedavg_non_iid_metrics.json",
        ),
        (
            "cic_fedavg_recovered_iid",
            "iid",
            "fedavg",
            "fedavg_recovered_csv_v1_iid_metrics.json",
        ),
        (
            "cic_fedavg_recovered_non_iid",
            "non_iid",
            "fedavg",
            "fedavg_recovered_csv_v1_non_iid_metrics.json",
        ),
        (
            "cic_poison_fedavg_iid",
            "iid",
            "fedavg_poisoned",
            "poison_fedavg_iid_metrics.json",
        ),
        (
            "cic_trust_honest_iid",
            "iid",
            "trust_weight",
            "trust_honest_iid_metrics.json",
        ),
        (
            "cic_trust_poison_iid",
            "iid",
            "trust_weight",
            "trust_poison_iid_metrics.json",
        ),
    ]

    cic_dir = RESULTS / "cicids2017"

    for exp_id, part, defense, fname in cic_specs:
        d = _load_json(cic_dir / fname)

        if not d:
            continue

        m = d.get("metrics", d)

        items.append(
            {
                "experiment": exp_id,
                "group": "legacy",
                "source_file": f"results/cicids2017/{fname}",
                "dataset": "cicids2017",
                "dataset_display": "CIC-IDS2017",
                "partition": part,
                "defense": defense,
                "task_type": "binary",
                "averaging": "binary",
                "model_type": (
                    "centralized_rf"
                    if exp_id == "cic_centralized_rf"
                    else "centralized_mlp"
                    if defense == "centralized"
                    else "federated_mlp"
                ),
                "dp_enabled": False,
                "dp_epsilon_rdp": None,
                "dp_delta": None,
                "dp_noise_multiplier": None,
                "dp_max_grad_norm": None,
                "dp_accountant": None,
                "tls_enabled": False,
                "quarantined_clients": [],
                "num_alerts": 0,
                "test_metrics": {
                    "accuracy": float(m.get("accuracy", 0.0)),
                    "precision": float(m.get("precision", 0.0)),
                    "recall": float(m.get("recall", 0.0)),
                    "f1_score": float(m.get("f1_score", 0.0)),
                    "confusion_matrix": m.get("confusion_matrix", [[0, 0], [0, 0]]),
                    "fpr": _compute_fpr(m.get("confusion_matrix")),
                },
            }
        )

    return items


def _format_rel_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved.as_posix())


def _collect_phishing_summary(mt_dir: Path) -> dict | None:
    real_metrics_path = mt_dir / "phishing_real_balanced_metrics.json"
    fallback_metrics_path = mt_dir / "phishing_metrics.json"
    fallback_model_exists = (MODELS / "multi_threat" / "phishing_rf.joblib").exists()

    try:
        info = get_active_model_info()
    except Exception:
        metrics = _load_json(fallback_metrics_path)
        if not metrics:
            return None
        payload = dict(metrics)
        payload.setdefault("roc_auc", None)
        payload.setdefault("fpr", None)
        payload.setdefault("confusion_matrix", None)
        payload["is_fallback"] = True
        payload["fallback_available"] = fallback_model_exists
        payload["metrics_path"] = _format_rel_path(fallback_metrics_path)
        return payload

    if info["is_fallback"]:
        metrics_path = fallback_metrics_path
    else:
        raw_metrics_path = info.get("metrics_path")
        candidate = (ROOT / raw_metrics_path) if raw_metrics_path and not Path(raw_metrics_path).is_absolute() else Path(raw_metrics_path) if raw_metrics_path else real_metrics_path
        metrics_path = candidate if candidate.exists() else fallback_metrics_path

    metrics = _load_json(metrics_path) or {}
    payload = dict(metrics)
    payload["source"] = info.get("source") or metrics.get("source")
    payload["model_variant"] = info.get("model_variant") or metrics.get("model_variant")
    payload["extractor_version"] = info.get("extractor_version") or metrics.get("extractor_version")
    payload["threshold"] = info.get("threshold")
    payload["threshold_status"] = info.get("threshold_status") or metrics.get("threshold_status")
    payload["is_fallback"] = bool(info["is_fallback"])
    payload["fallback_available"] = fallback_model_exists
    payload["model_path"] = info.get("model_path")
    payload["metrics_path"] = _format_rel_path(metrics_path)
    payload["roc_auc"] = metrics.get("roc_auc")
    payload["fpr"] = metrics.get("fpr")
    payload["confusion_matrix"] = metrics.get("confusion_matrix")
    payload["dataset_provenance"] = info.get("dataset_provenance") or metrics.get("dataset_provenance")
    payload["task_type"] = "binary"
    payload["averaging"] = "binary"
    payload["model_type"] = "centralized_rf"
    payload["is_synthetic"] = bool(payload["is_fallback"] or payload["source"] != "real_public_dataset")
    return payload


def _compute_binary_normal_metrics(entry: dict) -> tuple[str | None, float | None, float | None]:
    names = entry.get("class_names") or []
    normal_name = "Normal" if "Normal" in names else ("Benign" if "Benign" in names else None)
    if normal_name is None:
        return None, None, None

    cm = entry.get("confusion_matrix")
    if isinstance(cm, list) and len(cm) == len(names) and len(cm) >= 2:
        ni = names.index(normal_name)
        total = sum(sum(row) for row in cm)
        tn_bin = cm[ni][ni]
        fp_bin = sum(cm[ni]) - tn_bin
        fn_bin = sum(row[ni] for row in cm) - tn_bin
        tp_bin = total - tn_bin - fp_bin - fn_bin
        bin_fpr = float(fp_bin / (fp_bin + tn_bin)) if (fp_bin + tn_bin) > 0 else None
        bin_rec = float(tp_bin / (tp_bin + fn_bin)) if (tp_bin + fn_bin) > 0 else None
        return normal_name, bin_fpr, bin_rec

    pc = (entry.get("per_class") or {}).get(normal_name)
    if isinstance(pc, dict):
        tp_n, fp_n, fn_n, tn_n = pc.get("tp"), pc.get("fp"), pc.get("fn"), pc.get("tn")
        if all(isinstance(v, (int, float)) for v in (tp_n, fp_n, fn_n, tn_n)):
            bin_fpr = float(fn_n / (fn_n + tp_n)) if (fn_n + tp_n) > 0 else None
            bin_rec = float(tn_n / (tn_n + fp_n)) if (tn_n + fp_n) > 0 else None
            return normal_name, bin_fpr, bin_rec

    return normal_name, None, None


def _enrich_multiclass_ids(raw: dict) -> dict:
    source_paths = {
        "nslkdd": ROOT / "data" / "raw" / "KDDTest+.txt",
        "unsw_nb15": ROOT / "data" / "unsw_nb15" / "UNSW_NB15_testing-set.csv",
        "cicids2017": ROOT / "data" / "cicids2017" / "interim" / "cicids2017_sampled_v1.csv",
    }
    known_warnings = {
        "nslkdd": [
            "Official KDDTrain+/KDDTest+ split (125,973 train / 22,544 test); 664/22,544 (2.95%) test rows share exact feature vectors with train.",
            "Saved scikit-learn preprocessor was pickled with version 1.9.1 and loaded in the current runtime.",
            "Severe class imbalance (144.9x): R2L recall is 15.24% (2,411/2,887 predicted Normal) and U2R support is 67.",
        ],
        "unsw_nb15": [
            "High duplicate/overlap counts: 67,601 train and 26,387 test duplicate rows (excluding id), and 8,541/82,332 (10.37%) test rows match train feature vectors.",
            "train_multiclass_ids.py still references a missing parent path for UNSW-NB15 (evaluate_multiclass_ids.py resolves data/unsw_nb15/).",
            "Macro OvR FPR (3.59%) hides a 41.28% binary Normal false-alarm rate (15,272/37,000 Normal flows flagged as attacks).",
            "Severe class imbalance (840.9x): Analysis recall is 0.89% and DoS recall is 9.39%.",
        ],
        "cicids2017": [
            "Original multiclass source data/cicids2017/interim/cicids2017_sampled_v1.csv (78 features) is missing on disk; this snapshot cannot be re-evaluated and its 6x6 confusion matrix is null.",
            "Evaluation leakage: train_multiclass_ids.py and evaluate_multiclass_ids.py fit median imputation on the full dataset BEFORE train_test_split.",
            "Artificial class capping (max 30,000 rows/family before 80/20 split) yields 24,403 test rows (only 24.6% Benign) and is separate from the 69-feature binary FL split (147,299 test rows).",
            "Infiltration_Other groups multiple rare attacks and has only 10 test samples (600x imbalance).",
        ],
    }

    enriched = {}
    for key, val in (raw or {}).items():
        if not isinstance(val, dict):
            continue
        item = dict(val)
        normal_name, bin_fpr, bin_rec = _compute_binary_normal_metrics(item)
        src_path = source_paths.get(key)
        item["task_type"] = "multiclass"
        item["averaging"] = "macro"
        item["model_type"] = "centralized_mlp"
        item["evaluation_method"] = item.get("metrics_source")
        item["source_file"] = "results/multi_threat/summary.json"
        item["normal_class_name"] = normal_name
        item["binary_normal_fpr"] = bin_fpr
        item["binary_attack_recall"] = bin_rec
        item["source_data_present"] = src_path.exists() if src_path is not None else None
        item["source_data_path"] = _format_rel_path(src_path) if src_path is not None else None
        item["is_synthetic"] = item.get("source") != "real_public_dataset"
        item["evaluation_warnings"] = list(known_warnings.get(key, []))
        if item.get("confusion_matrix_note") and item["confusion_matrix_note"] not in item["evaluation_warnings"]:
            item["evaluation_warnings"].append(item["confusion_matrix_note"])
        enriched[key] = item
    return enriched


def _collect_malware_summary(mt_dir: Path) -> dict | None:
    path = mt_dir / "malware_metrics.json"
    metrics = _load_json(path)
    if not metrics:
        return None
    payload = dict(metrics)
    payload["task_type"] = "binary"
    payload["averaging"] = "binary"
    payload["model_type"] = "centralized_rf"
    payload["metrics_path"] = _format_rel_path(path)
    payload.setdefault("fpr", None)
    payload.setdefault("roc_auc", None)
    payload.setdefault("confusion_matrix", None)
    payload["is_synthetic"] = payload.get("source") != "real_public_dataset"
    return payload


def _collect_cc_tranco_summary() -> dict:
    """Expose verified Common Crawl + Tranco dataset metadata and honest experiment status."""
    phishing_dir = ROOT / "data" / "phishing"
    manifest_path = phishing_dir / "cc_tranco_manifest.json"
    csv_path = phishing_dir / "cc_tranco_legit.csv"
    mt_models_dir = MODELS / "multi_threat"
    mt_results_dir = RESULTS / "multi_threat"

    manifest = _load_json(manifest_path)
    csv_present = csv_path.exists()
    manifest_present = manifest is not None

    cc_model_files = sorted(
        _format_rel_path(p)
        for p in mt_models_dir.glob("*tranco*.joblib")
    ) if mt_models_dir.exists() else []
    cc_metrics_files = sorted(
        _format_rel_path(p)
        for p in mt_results_dir.glob("*tranco*.json")
    ) if mt_results_dir.exists() else []
    persisted_experiments = [
        {"path": rel, "data": _load_json(ROOT / rel)}
        for rel in cc_metrics_files
    ]

    dataset_info = None
    if manifest is not None:
        validation = manifest.get("validation") or {}
        total_urls = validation.get("total_urls")
        dataset_info = {
            "name": "Common Crawl + Tranco Legitimate URLs",
            "sources": ["Common Crawl Parquet URL Index (subset=warc)", "Tranco Top-Domains List"],
            "manifest_path": _format_rel_path(manifest_path),
            "csv_path": _format_rel_path(csv_path),
            "csv_present": csv_present,
            "csv_sha256": manifest.get("output_csv_sha256"),
            "collection_script": "src/multi_threat/collect_cc_tranco.py",
            "started_at": manifest.get("started_at"),
            "completed_at": manifest.get("completed_at"),
            "random_seed": manifest.get("random_seed"),
            "duckdb_version": manifest.get("duckdb_version"),
            "cc_crawl_id": manifest.get("cc_crawl_id"),
            "cc_crawl_meta": manifest.get("cc_crawl_meta"),
            "cc_parquet_manifest_sha256": manifest.get("cc_parquet_manifest_sha256"),
            "tranco_list_id": manifest.get("tranco_list_id"),
            "tranco_permanent_url": manifest.get("tranco_permanent_url"),
            "tranco_verification": manifest.get("tranco_verification"),
            "tranco_pool_size": manifest.get("tranco_pool_size"),
            "tranco_domains_after_hygiene": manifest.get("tranco_domains_after_hygiene"),
            "total_warc_shards_available": manifest.get("total_warc_shards_available"),
            "shards_queried": (manifest.get("filter_counters") or {}).get("shards_queried"),
            "shards_failed": (manifest.get("filter_counters") or {}).get("shards_failed"),
            "shard_sampling_mode": manifest.get("shard_sampling_mode"),
            "exclude_private_suffix": manifest.get("exclude_private_suffix"),
            "target_unique_domains": manifest.get("target_unique_domains"),
            "target_min_urls": manifest.get("target_min_urls"),
            "target_max_urls": manifest.get("target_max_urls"),
            "max_urls_per_domain": manifest.get("max_urls_per_domain"),
            "allow_partial": manifest.get("allow_partial"),
            "legitimate_samples": total_urls,
            "phishing_samples": 0,
            "unique_domains": validation.get("unique_domains"),
            "within_url_target_range": validation.get("within_url_target_range"),
            "validation_ok": validation.get("ok"),
            "duplicate_canonical_keys": validation.get("duplicate_canonical_keys"),
            "pdf_urls_found": validation.get("pdf_urls_found"),
            "non_200_count": validation.get("non_200_count"),
            "non_html_mime_count": validation.get("non_html_mime_count"),
            "has_www_share": validation.get("has_www_share"),
            "https_share": validation.get("https_share"),
            "bucket_counts": validation.get("bucket_counts"),
            "actual_bucket_shares": validation.get("actual_bucket_shares"),
            "target_bucket_shares": validation.get("target_bucket_shares"),
            "bucket_by_has_www": validation.get("bucket_by_has_www"),
            "top_tlds_and_multipart_suffixes": validation.get("top_tlds_and_multipart_suffixes"),
            "filter_counters": manifest.get("filter_counters"),
            "dedup_source_stats": manifest.get("dedup_source_stats"),
            "selection_stats": manifest.get("selection_stats"),
        }

    return {
        "dataset_present": bool(manifest_present and csv_present),
        "manifest_present": manifest_present,
        "csv_present": csv_present,
        "dataset": dataset_info,
        "persisted_training": {
            "model_present": bool(cc_model_files),
            "metrics_present": bool(cc_metrics_files),
            "model_files": cc_model_files,
            "metrics_files": cc_metrics_files,
            "experiments": persisted_experiments,
            "status": "persisted" if (cc_model_files or cc_metrics_files) else "not_persisted",
            "note": (
                "Persisted Common Crawl + Tranco artifacts found on disk."
                if (cc_model_files or cc_metrics_files)
                else (
                    "No trained Common Crawl + Tranco model checkpoint or saved metrics JSON "
                    "exists in models/multi_threat/ or results/multi_threat/. The dataset is "
                    "collected and verified on disk, while prior A/B evaluation was executed "
                    "in-memory only and was not persisted as a saved model or results file."
                )
            ),
        },
        "active_phishing_model": _collect_phishing_summary(mt_results_dir),
    }


def _collect_multi_threat_summary() -> dict:
    mt_dir = RESULTS / "multi_threat"

    return {
        "intrusion_multiclass": _enrich_multiclass_ids(_load_json(mt_dir / "summary.json") or {}),
        "phishing": _collect_phishing_summary(mt_dir),
        "malware": _collect_malware_summary(mt_dir),
    }


async def _record_and_broadcast_alert(alert: dict) -> dict:
    saved = insert_document("alerts", alert)
    await ws_manager.broadcast(
        {
            "type": "alert",
            "data": saved,
        }
    )
    return saved


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "storage": backend_status(),
        "tls": _read_tls_info().get("tls_cert_present", False),
    }


@app.get("/api/overview")
def overview():
    experiments = _collect_all_experiments()
    alerts = list_documents("alerts", limit=200)
    tls_info = _read_tls_info()
    mt = _collect_multi_threat_summary()

    # Audited functional modules (6 actual system modules derived from live repo/runtime evidence)
    tfl_v2_count = sum(1 for e in experiments if e.get("group") == "trustfl_v2")
    val_count = sum(1 for e in experiments if e.get("group") == "validation")
    legacy_count = sum(1 for e in experiments if e.get("group") == "legacy")
    tls_count = sum(1 for e in experiments if e.get("tls_enabled"))
    dp_count = sum(1 for e in experiments if e.get("dp_enabled"))
    cc_csv_present = (ROOT / "data" / "phishing" / "cc_tranco_legit.csv").exists()
    cc_ab_present = (RESULTS / "multi_threat" / "phishing_cc_tranco_ab_metrics.json").exists()
    ph_real_active = not bool((mt.get("phishing") or {}).get("is_fallback", True))

    functional_modules = [
        {
            "id": "FM1",
            "name": "Dataset Management & Preprocessing",
            "status": "Implemented",
            "proposal_refs": ["Module 1", "Module 5"],
            "implemented_features": [
                "Train-only OneHotEncoder & StandardScaler pipelines for binary NSL-KDD (122 feat), CIC-IDS2017 (69 feat), and UNSW-NB15 (194 feat).",
                "IID/Non-IID 3-client partitioning and separate server validation splits (e.g., 15,000-row NSL-KDD trust validation).",
                "Domain-grouped cleaning/deduplication for PhiUSIIL + Kaggle phishing URLs and shared v2_scheme_free extractor.",
                "Resumable Common Crawl + Tranco collector with pinned crawl/list IDs, private-suffix filtering, and bucket caps.",
            ],
            "source_files": [
                "src/data_preprocessing.py",
                "src/cicids2017_preprocessing.py",
                "src/unsw_preprocessing.py",
                "src/trustfl_datasets.py",
                "src/multi_threat/url_features.py",
                "src/multi_threat/collect_cc_tranco.py",
            ],
            "tested_functionality": [
                "tests/test_collect_cc_tranco.py (offline unit tests for shard selection, private suffix, bucket caps).",
                "Zero domain-overlap assertions verified across PhiUSIIL + Kaggle + CC+Tranco splits.",
            ],
            "saved_evidence": [
                "data/processed/, data/cicids2017/processed/, data/unsw_nb15/processed/",
                "data/phishing/cc_tranco_legit.csv + cc_tranco_manifest.json (31,713 legit URLs, 60/300 shards)"
                if cc_csv_present
                else "data/phishing/ (CC+Tranco CSV not found)",
            ],
            "remaining_work": [
                "Multiclass CIC-IDS2017 source CSV (cicids2017_sampled_v1.csv, 78 feat) is missing; median imputation in train_multiclass_ids.py ran pre-split.",
                "UNSW-NB15 has 10.37% test-vs-train feature overlap; train_multiclass_ids.py references a missing parent path.",
                "Common Crawl + Tranco is partial (31,713 vs 60,000 target min) and legitimate-only (0 phishing).",
            ],
        },
        {
            "id": "FM2",
            "name": "Federated Intrusion Detection",
            "status": "Implemented",
            "proposal_refs": ["Module 1"],
            "implemented_features": [
                "Flower + PyTorch IDSNet 3-client federated training orchestrator supporting IID and Non-IID partitions.",
                "FedAvg baseline alongside unified TrustFL v2 server/client training and seeded client randomness.",
                "End-to-end binary IDS evaluation saving confusion matrices, accuracy, precision, recall, F1, and per-round traces.",
            ],
            "source_files": [
                "src/model.py",
                "src/trustfl_client.py",
                "src/trustfl_server.py",
                "src/run_trustfl_experiment.py",
                "src/secure_fl_config.py",
            ],
            "tested_functionality": [
                "Verified via live /api/experiments across all 3 canonical IDS dataset keys (nslkdd, cicids2017, unsw_nb15).",
                "Seeded 3-seed NSL-KDD Non-IID reproducibility sweeps completed cleanly.",
            ],
            "saved_evidence": [
                f"{len(experiments)} total binary IDS result JSONs ({tfl_v2_count} TrustFL v2, {val_count} validation, {legacy_count} legacy).",
                "models/trustfl/ (saved PyTorch global checkpoints across all 3 IDS datasets).",
            ],
            "remaining_work": [
                "Multi-seed validation sweeps completed on NSL-KDD; equivalent multi-seed sweeps not yet run on CIC-IDS2017 and UNSW-NB15.",
                "Clients are simulated locally/Docker rather than deployed across real distributed organizational networks.",
            ],
        },
        {
            "id": "FM3",
            "name": "Differential Privacy & Secure Communication",
            "status": "Partially Implemented",
            "proposal_refs": ["Module 2"],
            "implemented_features": [
                "Opacus PrivacyEngine (RDP accountant) integrated inside src/trustfl_client.py with isolated DP virtualenv.",
                "gRPC TLS 1.2/1.3 certificate generator (CA + server RSA cert with SANs) and server/client cert loading.",
            ],
            "source_files": [
                "src/trustfl_client.py",
                "src/secure_fl_config.py",
                "src/generate_tls_certs.py",
                "certs/ca.crt, certs/server.crt",
            ],
            "tested_functionality": [
                f"Live /api/security/tls confirms active cert metadata (tls_cert_present={tls_info.get('tls_cert_present', False)}).",
                "Isolated DP venv executes clean non-DP NSL-KDD reproduction check.",
            ],
            "saved_evidence": [
                f"{tls_count} TLS-enabled FL run JSONs across NSL-KDD, CIC-IDS2017, and UNSW-NB15.",
                f"{dp_count} DP-enabled run JSONs with saved RDP ε/δ in results/trustfl/.",
            ],
            "remaining_work": [
                "DP comparative evaluation incomplete: 0 strictly matched DP vs. non-DP pairs exist yet.",
                "Saved DP JSONs omit noise_multiplier, max_grad_norm, and explicit accountant string.",
                "TLS uses self-signed local CA certificates; full production PKI and Docker Compose TLS deployment verification remain.",
            ],
        },
        {
            "id": "FM4",
            "name": "Reputation-Based Trust & Malicious Client Detection",
            "status": "Implemented",
            "proposal_refs": ["Module 3", "Module 4"],
            "implemented_features": [
                "Held-out server validation F1 + recall trust scoring with EMA smoothing (alpha=0.30).",
                "Three aggregation modes: fedavg, trust_weight, and trust_isolate (threshold 0.55, drop delta 0.20, peer gap 0.18).",
                "Norm-spike and cosine direction-anomaly checks with structured malicious-client alert logging.",
            ],
            "source_files": [
                "src/trustfl_server.py",
                "src/trustfl_client.py",
                "src/secure_fl_config.py",
                "results/trustfl/validation/summarize_validation.py",
                "results/trustfl/validation/summarize_attack_sweep.py",
            ],
            "tested_functionality": [
                "NSL-KDD Non-IID label_flip sweep (27 runs, seeds 42/43/44, start r1 & r2): 0 false isolations, 6/6 attackers caught.",
                "NSL-KDD Non-IID noise_poison & scaling_attack sweep (18 runs, seeds 42/43/44): 0 false isolations, 6/6 attackers caught.",
            ],
            "saved_evidence": [
                "results/trustfl/validation/validation_summary.md & .json (label_flip: trust_isolate 73.09% acc vs fedavg 24.26% at r2).",
                "results/trustfl/validation/attack_sweep_summary.md & .json (scaling: trust_isolate 70.11% F1 vs fedavg 0.00% F1).",
            ],
            "remaining_work": [
                "Adaptive/colluding Byzantine adversaries and multi-seed sweeps on CIC-IDS2017/UNSW-NB15 remain future work.",
                "Trust scoring depends on a clean representative server validation set.",
            ],
        },
        {
            "id": "FM5",
            "name": "Multi-Threat Detection",
            "status": "Partially Implemented",
            "proposal_refs": ["Module 5"],
            "implemented_features": [
                "Centralized multiclass IDS MLPs for NSL-KDD (5-class), CIC-IDS2017 (6-class), and UNSW-NB15 (10-class) with OvR FPR & binary Normal FPR.",
                "Real-dataset source-balanced phishing RF (phishing_rf_real_balanced.joblib, v2_scheme_free, t=0.60 provisional) with caching and automatic synthetic fallback.",
                "Separate Common Crawl + Tranco legit-only supplement and saved non-promoted A/B experimental candidate.",
                "Synthetic malware telemetry RF demo baseline (clearly labelled demo only, NOT real malware data).",
            ],
            "source_files": [
                "src/multi_threat/train_multiclass_ids.py",
                "src/multi_threat/evaluate_multiclass_ids.py",
                "src/multi_threat/phishing_detector.py",
                "src/multi_threat/train_phishing_balanced.py",
                "src/multi_threat/experiment_phishing_cc_tranco_ab.py",
                "src/multi_threat/malware_detector.py",
            ],
            "tested_functionality": [
                "tests/test_phishing_detector.py (6/6: real loading, caching, malformed port, advisory HTTP, fallback).",
                "Live /api/analyze/phishing & /api/multi-threat/summary verified (real phishing active: "
                + ("Yes" if ph_real_active else "No — fallback")
                + ").",
            ],
            "saved_evidence": [
                "results/multi_threat/summary.json (3 multiclass IDS evaluations).",
                "results/multi_threat/phishing_real_balanced_metrics.json (untouched 204,577-row test).",
                "results/multi_threat/phishing_cc_tranco_ab_metrics.json (experimental A/B; not promoted)."
                if cc_ab_present
                else "No persisted CC+Tranco A/B JSON found.",
                "results/multi_threat/malware_metrics.json (600-row synthetic demo baseline).",
            ],
            "remaining_work": [
                "Malware detector uses synthetic demo data only — real malware dataset integration (e.g., CIC-MalMem-2022) is pending.",
                "Phishing model retains www./deep-path shortcut bias; 90%+ target across all metrics not yet achieved.",
                "Multiclass CIC-IDS2017 lacks its original CSV and 6x6 confusion matrix; UNSW-NB15 shows 41.28% binary Normal FPR.",
            ],
        },
        {
            "id": "FM6",
            "name": "Backend, Visualization & Evaluation",
            "status": "Partially Implemented",
            "proposal_refs": ["Module 6"],
            "implemented_features": [
                "FastAPI backend with unified experiment, DP, TLS, multi-threat, CC+Tranco, alert, and JSON/HTML report APIs plus WebSocket feed.",
                "React presentation dashboard (7 tabs, interactive architecture diagram, grouped F1 bars, searchable history, scanners) and Streamlit companion dashboard (10 pages).",
            ],
            "source_files": [
                "backend/main.py, backend/inference.py, backend/reports.py, backend/storage.py",
                "frontend/src/App.jsx, frontend/src/Charts.jsx, frontend/src/ArchitectureDiagram.jsx, frontend/src/styles.css",
                "dashboard.py",
                "docker-compose.yml",
            ],
            "tested_functionality": [
                "22/22 automated regression tests passing (API metadata, phishing fallback, Streamlit AppTest, React consistency).",
                "Real headless Chrome CDP visual audit: 0 console errors, 0 network errors, 0 desktop/mobile overflow across 7 tabs.",
                "Vite production build verified clean.",
            ],
            "saved_evidence": [
                "tests/test_backend_phishing_api.py, tests/test_dashboard_consistency.py, tests/test_cc_tranco_streamlit.py.",
                "frontend/dist/ production build & backend/local_store/alerts.json.",
            ],
            "remaining_work": [
                "Running on Local JSON Fallback because MONGO_URI is unset; live MongoDB + Docker Compose full-stack deployment verification remains.",
                "Streamlit reports pre-existing UNSW partition_iid.npz schema mismatch ('client_indices' key absent).",
                "Alert-mutating actions and browser file-download dialogs were verified by code/href only during read-only visual audit.",
            ],
        },
    ]

    # Original approved proposal module names preserved verbatim for Proposal Alignment
    proposal_modules = [
        {
            "module": "Module 1",
            "name": "Federated Threat Intelligence",
            "status": "Implemented",
            "aligned_functional_modules": ["FM1", "FM2"],
            "detail": (
                "Mapped to FM1 (Dataset Management & Preprocessing) and FM2 "
                "(Federated Intrusion Detection): Flower/PyTorch federated training "
                "completed across NSL-KDD, CIC-IDS2017, and UNSW-NB15 (IID & Non-IID)."
            ),
        },
        {
            "module": "Module 2",
            "name": "Privacy-Preserving Security",
            "status": "Partially Implemented",
            "aligned_functional_modules": ["FM3"],
            "detail": (
                "Mapped to FM3 (Differential Privacy & Secure Communication): Opacus RDP "
                "DP and TLS 1.2/1.3 gRPC are code-implemented; strictly matched DP vs. "
                "non-DP comparison and production PKI verification remain."
            ),
        },
        {
            "module": "Module 3",
            "name": "Reputation-Based Learning",
            "status": "Implemented",
            "aligned_functional_modules": ["FM4"],
            "detail": (
                "Mapped to FM4 (Reputation-Based Trust & Malicious Client Detection): "
                "Validation F1/recall scoring, EMA smoothing, and trust-weighted "
                "aggregation implemented and verified on NSL-KDD Non-IID sweeps."
            ),
        },
        {
            "module": "Module 4",
            "name": "Malicious Participant Detection",
            "status": "Implemented",
            "aligned_functional_modules": ["FM4"],
            "detail": (
                "Mapped to FM4 (Reputation-Based Trust & Malicious Client Detection): "
                "Label-flipping (27 runs), noise poisoning, and scaling attacks (18 runs) "
                "evaluated with 0 false isolations and 12/12 trust_isolate detections."
            ),
        },
        {
            "module": "Module 5",
            "name": "Multi-Threat Detection",
            "status": "Partially Implemented",
            "aligned_functional_modules": ["FM5"],
            "detail": (
                "Mapped to FM5 (Multi-Threat Detection): 3 multiclass IDS MLPs and real "
                "phishing RF active (CC+Tranco A/B experimental); malware remains synthetic demo."
            ),
        },
        {
            "module": "Module 6",
            "name": "Visualization & Deployment",
            "status": "Partially Implemented",
            "aligned_functional_modules": ["FM6"],
            "detail": (
                "Mapped to FM6 (Backend, Visualization & Evaluation): FastAPI, React, "
                "Streamlit, WebSocket alerts, and reports verified; MongoDB + Docker "
                "Compose end-to-end deployment verification remains."
            ),
        },
    ]

    return {
        "project_title": (
            "AI-Based Privacy-Preserving Federated Intrusion Detection System "
            "with Reputation-Based Trust Aggregation"
        ),
        "kpis": {
            "total_experiments": len(experiments),
            "datasets_integrated": 3,
            "tls_encrypted_runs": sum(
                1 for e in experiments if e.get("tls_enabled")
            ),
            "dp_protected_runs": sum(
                1 for e in experiments if e.get("dp_enabled")
            ),
            "active_alerts": sum(
                1 for a in alerts if not a.get("acknowledged")
            ),
            "quarantined_events": sum(
                1 for a in alerts
                if a.get("category") == "malicious_client"
            ),
            "multiclass_models": len(
                mt.get("intrusion_multiclass", {})
            ),
        },
        "security_posture": {
            "tls_cert_present": tls_info.get("tls_cert_present", False),
            "tls_protocol": tls_info.get("protocol", "N/A"),
            "dp_framework": "Opacus (RDP Accountant)",
            "isolation_enabled": True,
        },
        "storage": backend_status(),
        "functional_modules": functional_modules,
        "proposal_modules": proposal_modules,
    }


@app.get("/api/experiments")
def list_experiments(dataset: str | None = None):
    exps = _collect_all_experiments()

    if dataset:
        want = _canonical_dataset_key(dataset)
        exps = [
            e for e in exps
            if want in _canonical_dataset_key(str(e.get("dataset", "")))
        ]

    return {"experiments": exps}


def _with_computed_fpr(data: dict) -> dict:
    out = dict(data)
    if isinstance(out.get("summary"), dict):
        s = dict(out["summary"])
        if isinstance(s.get("test_metrics"), dict):
            tm = dict(s["test_metrics"])
            if tm.get("fpr") is None:
                tm["fpr"] = _compute_fpr(tm.get("confusion_matrix"))
            s["test_metrics"] = tm
        out["summary"] = s
    return out


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    direct = RESULTS / "trustfl" / f"{experiment_id}.json"
    data = _load_json(direct)
    if data and "summary" in data:
        return _with_computed_fpr(data)
    for path in _collect_trustfl_paths():
        if path.stem == experiment_id:
            data = _load_json(path)
            if data and "summary" in data:
                return _with_computed_fpr(data)
    raise HTTPException(status_code=404, detail=f"Detailed TrustFL history not found for '{experiment_id}'")


def _compare_pair_reasons(dp_run: dict, non_dp_run: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for field, label in (
        ("dataset", "dataset"),
        ("partition", "partition"),
        ("defense", "defense strategy"),
        ("rounds", "rounds"),
        ("num_clients", "client count"),
        ("tls_enabled", "TLS setting"),
    ):
        if dp_run.get(field) != non_dp_run.get(field):
            reasons.append(f"{label} differs ({dp_run.get(field)} vs {non_dp_run.get(field)})")

    # Check reproducibility fields that may not be recorded in older JSONs
    for field, label in (
        ("seed", "seed"),
        ("attack", "attack"),
        ("poison_client", "poisoned client"),
        ("attack_start_round", "attack start round"),
    ):
        dv, nv = dp_run.get(field), non_dp_run.get(field)
        if dv is None or nv is None:
            reasons.append(f"{label} not recorded in JSON")
        elif dv != nv:
            reasons.append(f"{label} differs ({dv} vs {nv})")

    return (len(reasons) == 0, reasons)


def _check_dp_venv() -> dict:
    try:
        present = DP_VENV_PYTHON.exists()
        status = "available" if present else "not_found"
    except OSError:
        present = None
        status = "unknown_permission_denied"
    return {
        "dp_venv_path": str(DP_VENV_PYTHON.parent.parent),
        "dp_venv_present": present,
        "status": status,
        "note": "Isolated DP environment (leaves .venv untouched). Future DP runs executed with this interpreter are picked up automatically when saved under results/trustfl/.",
    }


@app.get("/api/dp/summary")
def dp_summary():
    experiments = _collect_all_experiments()
    tfl_runs = [e for e in experiments if e.get("group") in ("trustfl_v2", "validation")]
    dp_runs = [e for e in tfl_runs if e.get("dp_enabled")]
    non_dp_runs = [e for e in tfl_runs if not e.get("dp_enabled")]

    matched_pairs: list[dict] = []
    reference_pairs: list[dict] = []

    for dp_run in dp_runs:
        same_ds = [n for n in non_dp_runs if n.get("dataset") == dp_run.get("dataset")]
        found_strict = False
        for non_dp_run in same_ds:
            strict, reasons = _compare_pair_reasons(dp_run, non_dp_run)
            if strict:
                found_strict = True
                matched_pairs.append(
                    {
                        "strict_match": True,
                        "mismatch_reasons": [],
                        "dp_run": dp_run,
                        "non_dp_run": non_dp_run,
                        "delta_metrics": {
                            "accuracy": dp_run["test_metrics"]["accuracy"] - non_dp_run["test_metrics"]["accuracy"],
                            "precision": dp_run["test_metrics"]["precision"] - non_dp_run["test_metrics"]["precision"],
                            "recall": dp_run["test_metrics"]["recall"] - non_dp_run["test_metrics"]["recall"],
                            "f1_score": dp_run["test_metrics"]["f1_score"] - non_dp_run["test_metrics"]["f1_score"],
                            "fpr": (
                                dp_run["test_metrics"]["fpr"] - non_dp_run["test_metrics"]["fpr"]
                                if dp_run["test_metrics"].get("fpr") is not None
                                and non_dp_run["test_metrics"].get("fpr") is not None
                                else None
                            ),
                        },
                    }
                )
        if not found_strict and same_ds:
            # Prefer closest same-dataset reference run (fewest mismatch reasons)
            best = min(
                ((non_dp_run, _compare_pair_reasons(dp_run, non_dp_run)[1]) for non_dp_run in same_ds),
                key=lambda x: len(x[1]),
            )
            non_dp_run, reasons = best
            reference_pairs.append(
                {
                    "strict_match": False,
                    "mismatch_reasons": reasons,
                    "dp_run": dp_run,
                    "non_dp_run": non_dp_run,
                    "delta_metrics": {
                        "accuracy": dp_run["test_metrics"]["accuracy"] - non_dp_run["test_metrics"]["accuracy"],
                        "precision": dp_run["test_metrics"]["precision"] - non_dp_run["test_metrics"]["precision"],
                        "recall": dp_run["test_metrics"]["recall"] - non_dp_run["test_metrics"]["recall"],
                        "f1_score": dp_run["test_metrics"]["f1_score"] - non_dp_run["test_metrics"]["f1_score"],
                        "fpr": (
                            dp_run["test_metrics"]["fpr"] - non_dp_run["test_metrics"]["fpr"]
                            if dp_run["test_metrics"].get("fpr") is not None
                            and non_dp_run["test_metrics"].get("fpr") is not None
                            else None
                        ),
                    },
                }
            )

    return {
        "environment": _check_dp_venv(),
        "counts": {
            "dp_runs": len(dp_runs),
            "non_dp_runs": len(non_dp_runs),
            "strict_matched_pairs": len(matched_pairs),
            "reference_pairs": len(reference_pairs),
        },
        "dp_runs": dp_runs,
        "non_dp_runs": non_dp_runs,
        "matched_pairs": matched_pairs,
        "reference_pairs": reference_pairs,
        "schema_gaps": [
            "dp_noise_multiplier (not saved in existing JSONs; shown as Not available)",
            "dp_max_grad_norm (not saved in existing JSONs; shown as Not available)",
            "dp_accountant (not explicitly saved in existing JSONs; RDP is implied by dp_epsilon_rdp)",
            "seed / attack / poison_client / attack_start_round (not saved in existing JSONs)",
        ],
    }


@app.get("/api/multi-threat/summary")
def multi_threat_summary():
    return _collect_multi_threat_summary()


@app.get("/api/multi-threat/phishing/cc-tranco")
def cc_tranco_summary():
    return _collect_cc_tranco_summary()


@app.get("/api/multi-threat/samples")
def multi_threat_samples(dataset: str | None = None):
    samples = _load_json(
        RESULTS / "multi_threat" / "sample_records.json"
    ) or []

    if dataset:
        samples = [
            s for s in samples
            if s.get("dataset") == dataset
        ]

    return {"samples": samples}


@app.get("/api/security/tls")
def tls_status():
    return _read_tls_info()


@app.get("/api/alerts")
def get_alerts(
    limit: int = Query(100, ge=1, le=500),
    severity: str | None = None,
):
    alerts = list_documents("alerts", limit=limit)

    if severity:
        alerts = [
            a for a in alerts
            if a.get("severity") == severity
        ]

    return {
        "alerts": alerts,
        "storage": backend_status(),
    }


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: str):
    updated = update_alert_ack(alert_id, True)

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Alert not found",
        )

    return {"alert": updated}


@app.delete("/api/alerts/clear")
def clear_alerts():
    clear_collection("alerts")
    return {"status": "cleared"}


@app.post("/api/alerts/simulate")
async def simulate_alert():
    scenarios = [
        (
            "critical",
            "malicious_client",
            "Scaling Attack Blocked (Client 2)",
            "Gradient norm exceeded 4.2x peer median; client_2 quarantined with aggregation weight 0.00.",
        ),
        (
            "critical",
            "intrusion",
            "DDoS Flood Detected (CIC-IDS2017)",
            "High-rate SYN/HTTP flood signature detected at edge sensor org-bank-01 (confidence 98.4%).",
        ),
        (
            "warning",
            "phishing",
            "Suspicious Credential URL Flagged",
            "Inbound link http://secure-paypal-login.verify-account.tk flagged with 94.2% phishing risk.",
        ),
        (
            "critical",
            "malware",
            "Packed Binary Telemetry Alert",
            "Unsigned executable with Shannon entropy 7.62 and process injection calls intercepted.",
        ),
    ]

    sev, cat, title, msg = random.choice(scenarios)

    alert = await _record_and_broadcast_alert(
        {
            "alert_id": (
                f"sim-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
            ),
            "source": "live_simulator",
            "category": cat,
            "severity": sev,
            "title": title,
            "message": msg,
            "acknowledged": False,
        }
    )

    return {"alert": alert}


class PhishingRequest(BaseModel):
    url: str = Field(..., min_length=3)


class MalwareRequest(BaseModel):
    file_size_kb: float = 120.0
    shannon_entropy: float = 7.4
    suspicious_api_calls: float = 15.0
    is_packed: float = 1.0
    is_signed: float = 0.0
    outbound_connections: float = 8.0
    registry_modifications: float = 7.0
    process_injections: float = 2.0
    unsigned_dll_imports: float = 5.0
    embedded_urls_ips: float = 4.0
    has_script_macro: float = 0.0
    section_entropy_variance: float = 1.8


class IntrusionRequest(BaseModel):
    dataset: str = Field(
        ...,
        pattern="^(nslkdd|cicids2017|unsw_nb15)$",
    )
    features: dict[str, Any]


@app.post("/api/analyze/phishing")
async def analyze_phishing(req: PhishingRequest):
    result = predict_url(req.url)

    if result["is_threat"]:
        await _record_and_broadcast_alert(
            {
                "alert_id": (
                    f"phish-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
                ),
                "source": "phishing_detector",
                "category": "phishing",
                "severity": result["severity"],
                "title": (
                    f"Phishing URL Detected "
                    f"({result['risk_score'] * 100:.1f}% risk)"
                ),
                "message": (
                    f"Flagged URL: {req.url} | Indicators: "
                    f"{', '.join(result['indicators'][:3]) or 'lexical anomalies'}."
                ),
                "metadata": {
                    "model_source": result["model_source"],
                    "model_variant": result.get("model_variant"),
                    "threshold": result["threshold"],
                    "is_fallback": result["is_fallback"],
                    "risk_score": result["risk_score"],
                },
                "acknowledged": False,
            }
        )

    return result


@app.post("/api/analyze/malware")
async def analyze_malware(req: MalwareRequest):
    result = predict_malware(req.model_dump())

    if result["is_threat"]:
        await _record_and_broadcast_alert(
            {
                "alert_id": (
                    f"mal-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
                ),
                "source": "malware_detector",
                "category": "malware",
                "severity": result["severity"],
                "title": f"Malware Alert: {result['family']}",
                "message": (
                    f"Risk score {result['risk_score'] * 100:.1f}% | Indicators: "
                    f"{', '.join(result['indicators'][:3]) or 'anomalous telemetry'}."
                ),
                "metadata": {
                    "model_source": result["model_source"],
                    "family": result["family"],
                },
                "acknowledged": False,
            }
        )

    return result


@app.post("/api/analyze/intrusion")
async def analyze_intrusion(req: IntrusionRequest):
    try:
        result = predict_intrusion(req.dataset, req.features)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if result["is_threat"]:
        await _record_and_broadcast_alert(
            {
                "alert_id": (
                    f"ids-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
                ),
                "source": f"multiclass_ids_{req.dataset}",
                "category": "intrusion",
                "severity": result["severity"],
                "title": (
                    f"Intrusion Detected: {result['verdict']} "
                    f"({req.dataset.upper()})"
                ),
                "message": (
                    f"Multi-class IDS classified flow as "
                    f"{result['verdict']} with "
                    f"{result['confidence'] * 100:.1f}% confidence."
                ),
                "metadata": {
                    "dataset": req.dataset,
                    "verdict": result["verdict"],
                    "confidence": result["confidence"],
                },
                "acknowledged": False,
            }
        )

    return result


@app.get("/api/reports/threat-intel")
def threat_intel_report(
    format: str = Query("json", pattern="^(json|html)$"),
):
    report = build_json_report(
        overview=overview(),
        experiments=_collect_all_experiments(),
        multi_threat=_collect_multi_threat_summary(),
        alerts=list_documents("alerts", limit=200),
    )

    if format == "html":
        return HTMLResponse(
            content=build_html_report(report),
            headers={
                "Content-Disposition": (
                    'attachment; filename="trustfl_threat_intel_report.html"'
                )
            },
        )

    return JSONResponse(
        content=report,
        headers={
            "Content-Disposition": (
                'attachment; filename="trustfl_threat_intel_report.json"'
            )
        },
    )


@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    await ws_manager.connect(websocket)

    try:
        await websocket.send_json(
            {
                "type": "connected",
                "message": "Connected to TrustFL-IDS real-time alert stream.",
            }
        )

        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
