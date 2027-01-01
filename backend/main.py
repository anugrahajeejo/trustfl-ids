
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
                "dataset": ds_name.lower().replace("-", "_"),
                "dataset_display": ds_name,
                "partition": part,
                "defense": defense,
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


def _collect_multi_threat_summary() -> dict:
    mt_dir = RESULTS / "multi_threat"

    return {
        "intrusion_multiclass": _load_json(mt_dir / "summary.json") or {},
        "phishing": _load_json(mt_dir / "phishing_metrics.json"),
        "malware": _load_json(mt_dir / "malware_metrics.json"),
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

    # Proposal module implementation status
    proposal_modules = [
        {
            "module": "Module 1",
            "name": "Federated Threat Intelligence",
            "status": "Implemented",
            "detail": (
                "Flower and PyTorch federated training, client-side learning "
                "and server aggregation are implemented across NSL-KDD, "
                "CICIDS2017 and UNSW-NB15, with IID and Non-IID experiments. "
                "Further performance evaluation is ongoing."
            ),
        },
        {
            "module": "Module 2",
            "name": "Privacy-Preserving Security",
            "status": "Partially Implemented",
            "detail": (
                "Opacus differential privacy with RDP accounting and TLS "
                "encrypted gRPC communication are integrated. Comprehensive "
                "privacy-budget analysis and security validation remain."
            ),
        },
        {
            "module": "Module 3",
            "name": "Reputation-Based Learning",
            "status": "Implemented",
            "detail": (
                "Validation-based F1 and recall trust scoring, EMA smoothing "
                "and trust-based weighted aggregation are implemented. "
                "Broader evaluation across Non-IID conditions is ongoing."
            ),
        },
        {
            "module": "Module 4",
            "name": "Malicious Participant Detection",
            "status": "Partially Implemented",
            "detail": (
                "Label-flipping and scaling attacks have been experimentally "
                "tested with trust-based isolation. Noise-poisoning validation "
                "and broader robustness testing remain."
            ),
        },
        {
            "module": "Module 5",
            "name": "Multi-Threat Detection",
            "status": "Partially Implemented",
            "detail": (
                "Multi-class intrusion detection pipelines are developed for "
                "three datasets. Phishing URL and malware components require "
                "further integration and end-to-end validation."
            ),
        },
        {
            "module": "Module 6",
            "name": "Visualization & Deployment",
            "status": "Partially Implemented",
            "detail": (
                "FastAPI backend, React dashboard, WebSocket alerts and cloud "
                "configuration are developed. MongoDB integration, Docker "
                "validation and complete end-to-end deployment testing remain."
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
        "proposal_modules": proposal_modules,
    }


@app.get("/api/experiments")
def list_experiments(dataset: str | None = None):
    exps = _collect_all_experiments()

    if dataset:
        exps = [
            e for e in exps
            if dataset.lower() in str(e.get("dataset", "")).lower()
        ]

    return {"experiments": exps}


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    direct = RESULTS / "trustfl" / f"{experiment_id}.json"
    data = _load_json(direct)
    if data and "summary" in data:
        return data
    for path in _collect_trustfl_paths():
        if path.stem == experiment_id:
            data = _load_json(path)
            if data and "summary" in data:
                return data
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
