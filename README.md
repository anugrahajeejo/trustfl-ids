# TrustFL-IDS: AI-Based Privacy-Preserving Federated Intrusion Detection System with Reputation-Based Trust Aggregation

SCMS School of Engineering and Technology — Department of CSE (`CSD 415`, Batch 2023–2027, Group 9).

## Proposal Module Mapping

| Module | Implementation | Key Files |
|---|---|---|
| **Module 1 – Federated Threat Intelligence** | Flower + PyTorch federated training across **NSL-KDD**, **CIC-IDS2017**, and **UNSW-NB15** (IID & Non-IID) | `src/trustfl_server.py`, `src/trustfl_client.py`, `src/trustfl_datasets.py` |
| **Module 2 – Privacy-Preserving Security** | **Opacus Differential Privacy** (RDP accountant, `epsilon`/`delta`) + **TLS/SSL gRPC encryption** (2048-bit RSA Root CA & SAN server cert) | `src/generate_tls_certs.py`, `src/secure_fl_config.py` |
| **Module 3 – Reputation-Based Learning** | Server-side validation scoring (`0.5 * F1 + 0.5 * Recall`), EMA smoothing (`0.7 / 0.3`), dynamic weighted aggregation | `src/trustfl_server.py` |
| **Module 4 – Malicious Participant Detection** | Detects & **isolates/quarantines** (`weight = 0.0`) label-flip, noise poisoning, and scaling attacks with peer-gap, norm-spike & cosine anomaly checks | `src/trustfl_server.py`, `src/run_trustfl_experiment.py` |
| **Module 5 – Multi-Threat Detection** | Real multi-class IDS MLPs (NSL-KDD 5-class, UNSW-NB15 10-class, CIC-IDS2017 6-class) + **Phishing URL** & **Malware telemetry** detectors (pluggable CSVs) | `src/multi_threat/train_multiclass_ids.py`, `phishing_detector.py`, `malware_detector.py` |
| **Module 6 – Visualization & Deployment** | **FastAPI** backend + **MongoDB** (with automatic local JSON fallback) + **WebSocket** live alerts + downloadable **HTML/JSON Threat Intel Reports** + **React.js** SOC dashboard + **Docker** & cloud configs (`render.yaml`, `frontend/vercel.json`) | `backend/`, `frontend/`, `docker-compose.yml` |

> The original Streamlit research dashboard (`dashboard.py`) is preserved unchanged alongside the new FastAPI + React.js application.

## Quick Start (Local Development)

### 1. Generate TLS Certificates for Flower
```bash
python src/generate_tls_certs.py
```

### 2. Run a Privacy-Preserving Federated Experiment (TLS + DP + Malicious Isolation)
```bash
python src/run_trustfl_experiment.py \
  --dataset nslkdd --partition iid --defense trust_isolate \
  --experiment nslkdd_tls_dp_trust_isolate_label_flip \
  --rounds 6 --dp --tls --poison-client 2 --attack label_flip --attack-start-round 2
```

Supported options:
- `--dataset`: `nslkdd`, `cicids2017`, `unsw_nb15`
- `--partition`: `iid`, `non_iid`
- `--defense`: `fedavg`, `trust_weight`, `trust_isolate`
- `--attack`: `none`, `label_flip`, `noise_poison`, `scaling_attack`
- `--dp`: enable Opacus Differential Privacy
- `--tls`: enable TLS/SSL encrypted gRPC channel

### 3. Train Multi-Threat Detectors
```bash
python src/multi_threat/train_multiclass_ids.py
python src/multi_threat/phishing_detector.py
python src/multi_threat/malware_detector.py
```
> **Honesty Note:** The 3 multi-class IDS models are trained on the real public datasets (`NSL-KDD`, `CIC-IDS2017`, `UNSW-NB15`). For Phishing and Malware, if real CSV datasets are not placed in `data/phishing/phishing.csv` or `data/malware/malware.csv`, the scripts train clearly labeled `synthetic_demo_baseline` models for end-to-end scanner/alert testing. Drop in real datasets (e.g., PhiUSIIL Phishing URLs / CIC-MalMem-2022) and re-run to replace them automatically.

### 4. Start the FastAPI Backend
```bash
set PYTHONPATH=backend;src
uvicorn main:app --reload --port 8000
```
- API Docs: `http://localhost:8000/docs`
- WebSocket Alerts: `ws://localhost:8000/ws/alerts`
- Threat Intel Report: `http://localhost:8000/api/reports/threat-intel?format=html`

Without `MONGO_URI`, the backend automatically persists alerts to `backend/local_store/`. Set `MONGO_URI=mongodb://localhost:27017` to use MongoDB seamlessly.

### 5. Start the React.js SOC Dashboard
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Docker Deployment
```bash
# Start MongoDB + FastAPI backend + React/Nginx frontend
docker compose up --build

# Also run a containerized TLS + DP federated training round
docker compose --profile federated up --build
```

## Cloud Deployment
- **Backend (Render):** Use `render.yaml` and set `MONGO_URI` (e.g., MongoDB Atlas).
- **Frontend (Vercel):** Deploy `frontend/` using `frontend/vercel.json`.
