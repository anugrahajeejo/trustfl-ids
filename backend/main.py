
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

from inference import predict_intrusion, predict_malware, predict_url
from reports import build_html_report, build_json_report
from storage import (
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


def _collect_all_experiments() -> list[dict]:
    items: list[dict] = []

    # 1. Unified TrustFL runs (TLS + DP + Isolation)
    tfl_dir = RESULTS / "trustfl"

    if tfl_dir.exists():
        for path in sorted(tfl_dir.glob("*.json")):
            data = _load_json(path)

            if data and "summary" in data:
                s = dict(data["summary"])
                s["group"] = "trustfl_v2"
                items.append(s)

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
                "dataset": ds_name.lower().replace("-", "_"),
                "dataset_display": ds_name,
                "partition": part,
                "defense": defense,
                "dp_enabled": dp,
                "tls_enabled": False,
                "quarantined_clients": [],
                "num_alerts": 0,
                "test_metrics": {
                    "accuracy": float(m.get("accuracy", 0.0)),
                    "precision": float(m.get("precision", 0.0)),
                    "recall": float(m.get("recall", 0.0)),
                    "f1_score": float(m.get("f1_score", 0.0)),
                    "confusion_matrix": m.get(
                        "confusion_matrix",
                        [[0, 0], [0, 0]],
                    ),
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
                "dataset": "cicids2017",
                "dataset_display": "CIC-IDS2017",
                "partition": part,
                "defense": defense,
                "dp_enabled": False,
                "tls_enabled": False,
                "quarantined_clients": [],
                "num_alerts": 0,
                "test_metrics": {
                    "accuracy": float(m.get("accuracy", 0.0)),
                    "precision": float(m.get("precision", 0.0)),
                    "recall": float(m.get("recall", 0.0)),
                    "f1_score": float(m.get("f1_score", 0.0)),
                    "confusion_matrix": m.get(
                        "confusion_matrix",
                        [[0, 0], [0, 0]],
                    ),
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
    path = RESULTS / "trustfl" / f"{experiment_id}.json"
    data = _load_json(path)

    if data:
        return data

    raise HTTPException(
        status_code=404,
        detail=f"Detailed TrustFL history not found for '{experiment_id}'",
    )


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
