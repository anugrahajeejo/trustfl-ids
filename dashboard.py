
import json
import os
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS AND PAGE CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
API_BASE_URL = os.getenv("TRUSTFL_API_URL", "http://127.0.0.1:8000").rstrip("/")

CIC_DATA = ROOT / "data" / "cicids2017" / "processed"
NSL_DATA = ROOT / "data" / "processed"
UNSW_DATA = ROOT / "data" / "unsw_nb15" / "processed"

st.set_page_config(
    page_title="Federated IDS | Research Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI-Based Federated Cyber Threat Detection System")

st.caption(
    "Intrusion Detection using Machine Learning, "
    "Federated Learning, and Reputation-Based Trust Aggregation"
)


# ============================================================
# 2. REUSABLE DATA LOADING FUNCTIONS
# ============================================================

def load_json(path):
    """Load a JSON file if it exists."""
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        st.warning(f"Could not read {path.name}: {error}")

    return None


def load_metrics(filename, directory=RESULTS):
    return load_json(directory / filename)


def load_npz_summary(path):
    """Read dataset dimensions and label distribution."""
    if not path.exists():
        return None

    try:
        with np.load(path) as data:
            X_shape = data["X"].shape
            y = data["y"].astype(np.int64)

        return {
            "records": len(y),
            "features": X_shape[1],
            "benign": int(np.sum(y == 0)),
            "attacks": int(np.sum(y == 1)),
            "attack_rate": float(np.mean(y == 1)),
        }

    except (OSError, KeyError, ValueError) as error:
        st.warning(f"Could not inspect {path.name}: {error}")
        return None


def load_partition_summary(path, training_data_path=None):
    """
    Load a project-generated partition file and calculate
    the number of normal and attack records for each client.

    Only load trusted project-generated partition files.
    """
    if not path.exists():
        return None

    if training_data_path is None:
        training_data_path = CIC_DATA / "train_trust.npz"

    if not training_data_path.exists():
        return None

    try:
        with np.load(path, allow_pickle=True) as data:
            client_indices = data["client_indices"]

            partitions = [
                np.asarray(indices, dtype=np.int64)
                for indices in client_indices
            ]

        with np.load(training_data_path) as data:
            y = data["y"].astype(np.int64)

        rows = []

        for client_id, indices in enumerate(partitions):
            labels = y[indices]

            rows.append({
                "Client": f"Client {client_id}",
                "Records": len(indices),
                "Benign": int(np.sum(labels == 0)),
                "Attacks": int(np.sum(labels == 1)),
                "Attack Rate (%)": float(
                    np.mean(labels == 1) * 100
                ),
            })

        return pd.DataFrame(rows)

    except (OSError, KeyError, ValueError, IndexError) as error:
        st.warning(f"Could not load {path.name}: {error}")
        return None


def api_get(path, timeout=4.0):
    """Fetch JSON from the shared FastAPI backend. Returns (data, error)."""
    url = f"{API_BASE_URL}{path}"
    req = urllib_request.Request(url, method="GET")
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib_error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        return None, f"HTTP {exc.code} from {path}: {body or exc.reason}"
    except Exception as exc:
        return None, f"Could not reach FastAPI backend at {url}: {exc}"


def api_post(path, payload, timeout=10.0):
    """POST JSON to the shared FastAPI backend. Returns (data, error)."""
    url = f"{API_BASE_URL}{path}"
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib_error.HTTPError as exc:
        err_text = ""
        try:
            raw = exc.read().decode("utf-8", errors="ignore")
            parsed = json.loads(raw)
            err_text = parsed.get("detail") or raw
        except Exception:
            err_text = str(exc.reason)
        return None, f"HTTP {exc.code} from {path}: {err_text}"
    except Exception as exc:
        return None, f"Could not reach FastAPI backend at {url}: {exc}"


def render_phishing_scanner(ph_info=None, form_key="streamlit_phishing_scan_form"):
    """Shared live phishing URL scanner backed by FastAPI /api/analyze/phishing."""
    st.subheader("Live Phishing URL Scanner (FastAPI /api/analyze/phishing)")
    if isinstance(ph_info, dict):
        ph_fallback = bool(ph_info.get("is_fallback")) or ph_info.get("source") != "real_public_dataset"
        thr_label = fmt_num(ph_info.get("threshold"), 2)
        if ph_info.get("threshold_status"):
            thr_label = f"{thr_label} ({ph_info['threshold_status']})"
        if ph_fallback:
            st.warning(
                "Active scanner model: Synthetic fallback baseline. Predictions do not reflect "
                "real-dataset model performance."
            )
        st.caption(
            f"Active model: `{ph_info.get('model_path') or 'Not available'}` | "
            f"Variant: `{ph_info.get('model_variant') or 'Not available'}` | "
            f"Threshold: `{thr_label}` | "
            f"Fallback: `{'Yes (Synthetic)' if ph_fallback else 'No'}`"
        )
    else:
        st.caption("Active phishing model metadata is currently unavailable from FastAPI.")

    with st.form(form_key):
        url_input = st.text_input(
            "Target URL",
            value="https://www.google.com",
            placeholder="https://example.com",
        )
        submitted = st.form_submit_button("Scan URL")
    if submitted:
        trimmed = url_input.strip()
        if not trimmed:
            st.error("Please enter a URL to scan.")
        else:
            with st.spinner("Scanning URL via FastAPI..."):
                scan_res, scan_err = api_post("/api/analyze/phishing", {"url": trimmed})
            if scan_err:
                st.error(f"Phishing scan failed: {scan_err}")
            elif isinstance(scan_res, dict):
                res_fallback = bool(scan_res.get("is_fallback")) or (
                    bool(scan_res.get("model_source")) and scan_res.get("model_source") != "real_public_dataset"
                )
                if res_fallback:
                    st.warning("Fallback active: this prediction came from the synthetic baseline model.")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Verdict", str(scan_res.get("verdict") or "Unknown"))
                c2.metric("Risk Score", fmt_pct(scan_res.get("risk_score")))
                c3.metric("Confidence", fmt_pct(scan_res.get("confidence")))
                c4.metric("Threshold", fmt_num(scan_res.get("threshold"), 2))
                indicators = scan_res.get("indicators") or []
                if indicators:
                    st.markdown("**Indicators:**")
                    for ind in indicators:
                        st.write(f"- {ind}")
                st.caption(
                    f"Model source: {scan_res.get('model_source') or 'Not available'} | "
                    f"Variant: {scan_res.get('model_variant') or 'Not available'} | "
                    f"Extractor: {scan_res.get('extractor_version') or 'Not available'} | "
                    f"Fallback: {'Yes (Synthetic)' if res_fallback else 'No'}"
                )


def fmt_pct(value):
    if isinstance(value, (int, float)) and np.isfinite(value):
        return f"{float(value) * 100:.2f}%"
    return "Not available"


def fmt_num(value, digits=2):
    if isinstance(value, (int, float)) and np.isfinite(value):
        return f"{float(value):.{digits}f}"
    return "Not available"


def compute_binary_fpr(metrics):
    """Compute exact binary Normal/Benign FPR = FP / (FP + TN) from a 2x2 CM."""
    if not isinstance(metrics, dict):
        return None
    cm = metrics.get("confusion_matrix")
    if not isinstance(cm, list) or len(cm) != 2 or not isinstance(cm[0], list) or len(cm[0]) < 2:
        return None
    try:
        tn, fp = float(cm[0][0]), float(cm[0][1])
    except (TypeError, ValueError):
        return None
    denom = tn + fp
    if denom <= 0:
        return None
    return fp / denom


def metric_value(metrics, key, default=None):
    """Safely read a metric from a JSON dictionary."""
    if not isinstance(metrics, dict):
        return default

    if key == "binary_fpr":
        return compute_binary_fpr(metrics)

    return metrics.get(key, default)


def show_metric_cards(metrics, labels=None):
    """Display binary classification metrics including Normal/Benign FPR when CM exists."""
    if not isinstance(metrics, dict):
        st.info("Metrics file is not available yet.")
        return

    labels = labels or [
        ("Accuracy", "accuracy"),
        ("Precision (Binary)", "precision"),
        ("Recall (Binary)", "recall"),
        ("F1-score (Binary)", "f1_score"),
        ("Binary FPR (Normal)", "binary_fpr"),
    ]

    columns = st.columns(len(labels))

    for column, (label, key) in zip(columns, labels):
        value = metric_value(metrics, key)

        if value is None:
            column.metric(label, "Not available")
        else:
            column.metric(label, f"{float(value):.2%}")


def show_confusion_matrix(metrics, title):
    """Display a confusion matrix when available."""
    if not isinstance(metrics, dict):
        st.info(f"{title}: metrics are not available.")
        return

    matrix = metrics.get("confusion_matrix")

    if matrix is None:
        st.info(
            f"{title}: confusion matrix not found in the results file."
        )
        return

    try:
        matrix = np.asarray(matrix, dtype=int)

        if matrix.shape != (2, 2):
            st.warning(f"{title}: expected a 2 × 2 confusion matrix.")
            return

        frame = pd.DataFrame(
            matrix,
            index=["Actual Normal", "Actual Attack"],
            columns=["Predicted Normal", "Predicted Attack"],
        )

        st.subheader(title)
        st.dataframe(frame, use_container_width=True)

        tn, fp = matrix[0]
        fn, tp = matrix[1]

        a, b, c, d, e = st.columns(5)
        a.metric("True Negatives", f"{tn:,}")
        b.metric("False Positives", f"{fp:,}")
        c.metric("False Negatives", f"{fn:,}")
        d.metric("True Positives", f"{tp:,}")
        e.metric(
            "Binary FPR (Normal)",
            f"{(fp / (fp + tn)):.2%}" if (fp + tn) > 0 else "Not available",
        )

    except (ValueError, TypeError):
        st.warning(f"{title}: could not display the confusion matrix.")


def show_metrics_comparison(models):
    """Compare available binary classification metrics from multiple experiments."""
    metric_keys = [
        ("Accuracy", "accuracy"),
        ("Precision (Binary)", "precision"),
        ("Recall (Binary)", "recall"),
        ("F1-score (Binary)", "f1_score"),
        ("Binary FPR", "binary_fpr"),
    ]

    rows = []

    for model_name, metrics in models.items():
        if not isinstance(metrics, dict):
            continue

        row = {"Experiment": model_name}

        for label, key in metric_keys:
            value = metric_value(metrics, key)

            row[label] = (
                float(value) * 100
                if value is not None
                else np.nan
            )

        rows.append(row)

    if not rows:
        st.info("No experiment metrics are available for comparison.")
        return

    frame = pd.DataFrame(rows).set_index("Experiment")

    st.dataframe(
        frame.style.format("{:.2f}%", na_rep="Not available"),
        use_container_width=True,
    )

    st.bar_chart(frame)


def show_history(filename, title):
    """Display training history when its format is supported."""
    path = RESULTS / filename

    if not path.exists():
        st.info(f"{title}: training history has not been saved here.")
        return

    history = load_json(path)

    if history is None:
        return

    st.subheader(title)

    if isinstance(history, list):
        frame = pd.DataFrame(history)

    elif isinstance(history, dict):
        for key in ("history", "round_history", "rounds"):
            if isinstance(history.get(key), list):
                frame = pd.DataFrame(history[key])
                break
        else:
            st.json(history)
            return

    else:
        st.json(history)
        return

    if frame.empty:
        st.info("The history file contains no recorded rounds.")
        return

    st.dataframe(frame, use_container_width=True)

    numeric_columns = frame.select_dtypes(
        include=np.number
    ).columns.tolist()

    if numeric_columns:
        st.line_chart(frame[numeric_columns])


# ============================================================
# 3. LOAD EXPERIMENT RESULTS
# ============================================================

# ---------------- NSL-KDD ----------------

nsl_central = load_metrics("mlp_centralised_metrics.json")
nsl_federated = load_metrics("federated_iid_metrics.json")

nsl_preprocessing = load_json(
    RESULTS / "preprocessing_summary.json"
)


# ---------------- CIC-IDS2017 ----------------

cic_central = load_metrics(
    "centralized_baseline_metrics.json",
    RESULTS / "cicids2017",
)

cic_iid = load_metrics(
    "fedavg_iid_metrics.json",
    RESULTS / "cicids2017",
)

cic_non_iid = load_metrics(
    "fedavg_non_iid_metrics.json",
    RESULTS / "cicids2017",
)

cic_train = load_npz_summary(CIC_DATA / "train.npz")
cic_test = load_npz_summary(CIC_DATA / "test.npz")

cic_trust_train = load_npz_summary(
    CIC_DATA / "train_trust.npz"
)

cic_validation = load_npz_summary(
    CIC_DATA / "validation.npz"
)

trust_iid_partition = load_partition_summary(
    CIC_DATA / "trust_partition_iid.npz",
    CIC_DATA / "train_trust.npz",
)

trust_non_iid_partition = load_partition_summary(
    CIC_DATA / "trust_partition_non_iid.npz",
    CIC_DATA / "train_trust.npz",
)


# ---------------- UNSW-NB15 ----------------

unsw_central = load_metrics(
    "unsw_centralized_metrics.json"
)

unsw_federated = load_metrics(
    "unsw_federated_metrics.json"
)

unsw_comparison = load_metrics(
    "unsw_model_comparison.json"
)

unsw_train = load_npz_summary(
    UNSW_DATA / "train.npz"
)

unsw_test = load_npz_summary(
    UNSW_DATA / "test.npz"
)

unsw_partition = load_partition_summary(
    UNSW_DATA / "partition_iid.npz",
    UNSW_DATA / "train.npz",
)


# ============================================================
# 4. SIDEBAR
# ============================================================

st.sidebar.title("Project Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Multi-Threat & Phishing Scanner",
        "Common Crawl + Tranco",
        "NSL-KDD Experiments",
        "CIC-IDS2017 Experiments",
        "UNSW-NB15 Experiments",
        "IID vs Non-IID",
        "Trust-Based Aggregation",
        "Training Histories",
        "Files and Implementation Status",
    ],
)

st.sidebar.divider()

st.sidebar.write(
    "**Datasets:** NSL-KDD + CIC-IDS2017 + UNSW-NB15"
)

st.sidebar.write("**Binary FL feature counts:** NSL 122 | CIC 69 | UNSW 194")
st.sidebar.write("**Federated clients:** 3")
st.sidebar.write("**Legacy baseline rounds:** CIC 10 (orig) | UNSW 20")
st.sidebar.write("**Shared FastAPI:**")
st.sidebar.code(API_BASE_URL, language=None)

st.sidebar.caption(
    "Legacy binary baselines load from local files. Multiclass IDS, "
    "phishing, malware, TrustFL v2, DP, and TLS status load from FastAPI "
    "as the single source of truth. Missing values are never fabricated."
)


# ============================================================
# 5. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Project Overview")

    st.markdown(
        """
        This project investigates machine-learning-based network
        intrusion detection and federated learning.

        The experiments use three datasets: NSL-KDD,
        CIC-IDS2017 and UNSW-NB15.

        The project includes centralized machine learning baselines,
        federated MLP training using FedAvg, and IID/non-IID
        data distribution experiments.

        A reputation-based trust aggregation method is a planned
        extension for evaluating client models and weighting
        their contributions to the global model.
        """
    )

    st.info(
        "This dashboard separates legacy binary baselines (local JSONs), "
        "TrustFL v2 / DP / TLS federated runs (FastAPI /api/experiments & /api/dp/summary), "
        "multiclass centralized IDS models, and binary phishing/malware detectors "
        "(FastAPI /api/multi-threat/summary). Never compare macro multiclass metrics "
        "directly against binary Attack metrics."
    )

    with st.spinner("Checking live FastAPI backend status..."):
        api_overview, api_ov_err = api_get("/api/overview")
    if api_ov_err:
        st.warning(f"Shared FastAPI backend unavailable ({api_ov_err}). Local baseline files remain visible below.")
    elif isinstance(api_overview, dict) and isinstance(api_overview.get("kpis"), dict):
        k = api_overview["kpis"]
        st.subheader("Live TrustFL-IDS Backend KPIs (FastAPI)")
        ka, kb, kc, kd, ke, kf = st.columns(6)
        ka.metric("Total Experiments", k.get("total_experiments", "N/A"))
        kb.metric("TLS-Encrypted Runs", k.get("tls_encrypted_runs", "N/A"))
        kc.metric("DP-Protected Runs", k.get("dp_protected_runs", "N/A"))
        kd.metric("Quarantine Events", k.get("quarantined_events", "N/A"))
        ke.metric("Multiclass IDS Models", k.get("multiclass_models", "N/A"))
        kf.metric("Active Alerts", k.get("active_alerts", "N/A"))

    st.subheader("Project at a glance")

    a, b, c, d = st.columns(4)

    a.metric("Datasets", "3")
    b.metric("Federated clients", "3")
    c.metric("NSL-KDD features", "122")
    d.metric("UNSW-NB15 features", "194")

    st.write("CIC-IDS2017 input features: 69")

    # ---------------- NSL-KDD OVERVIEW ----------------

    st.subheader("NSL-KDD: dataset and model results")

    if nsl_preprocessing:
        st.json(nsl_preprocessing, expanded=False)
    else:
        st.caption(
            "NSL-KDD preprocessing summary file was not found."
        )

    if nsl_central or nsl_federated:
        show_metrics_comparison({
            "NSL-KDD Centralized MLP": nsl_central,
            "NSL-KDD Federated MLP (FedAvg)": nsl_federated,
        })
    else:
        st.info("NSL-KDD metric files are not available.")

    # ---------------- CIC-IDS2017 OVERVIEW ----------------

    st.subheader("CIC-IDS2017: dataset and model results")

    cic_columns = st.columns(3)

    for column, label, summary in [
        (cic_columns[0], "Training set", cic_train),
        (cic_columns[1], "Validation set", cic_validation),
        (cic_columns[2], "Test set", cic_test),
    ]:
        with column:
            st.markdown(f"**{label}**")

            if summary:
                st.metric("Records", f"{summary['records']:,}")
                st.metric("Features", summary["features"])
                st.metric(
                    "Attack rate",
                    f"{summary['attack_rate']:.2%}",
                )
            else:
                st.info("Dataset file not found.")

    if cic_central or cic_iid or cic_non_iid:
        show_metrics_comparison({
            "CIC Centralized Random Forest": cic_central,
            "CIC IID FedAvg MLP": cic_iid,
            "CIC Non-IID FedAvg MLP": cic_non_iid,
        })
    else:
        st.info("CIC-IDS2017 metric files are not available.")

    # ---------------- UNSW-NB15 OVERVIEW ----------------

    st.subheader("UNSW-NB15: dataset and model results")

    unsw_columns = st.columns(2)

    for column, label, summary in [
        (unsw_columns[0], "Training set", unsw_train),
        (unsw_columns[1], "Testing set", unsw_test),
    ]:
        with column:
            st.markdown(f"**{label}**")

            if summary:
                st.metric("Records", f"{summary['records']:,}")
                st.metric("Features", summary["features"])
                st.metric(
                    "Attack rate",
                    f"{summary['attack_rate']:.2%}",
                )
            else:
                st.info("Dataset file not found.")

    if unsw_central or unsw_federated:
        show_metrics_comparison({
            "UNSW Centralized MLP": unsw_central,
            "UNSW Federated MLP (FedAvg)": unsw_federated,
        })
    else:
        st.info("UNSW-NB15 metric files are not available.")

    # ---------------- IMPLEMENTED WORKFLOW ----------------

    st.subheader("Implemented workflow")

    workflow = pd.DataFrame([
        {
            "Stage": 1,
            "Component": "Dataset preprocessing",
            "Status": "Implemented",
        },
        {
            "Stage": 2,
            "Component": "Centralized baselines",
            "Status": "Implemented",
        },
        {
            "Stage": 3,
            "Component": "IID and non-IID partitions",
            "Status": "Implemented for existing experiments",
        },
        {
            "Stage": 4,
            "Component": "Three-client FedAvg",
            "Status": "Implemented",
        },
        {
            "Stage": 5,
            "Component": "Federated model evaluation",
            "Status": "Implemented",
        },
        {
            "Stage": 6,
            "Component": "Trust-specific data partitions",
            "Status": "Implemented",
        },
        {
            "Stage": 7,
            "Component": "Trust-aware aggregation (TrustFL v2)",
            "Status": (
                "Implemented (results under results/trustfl/)"
                if (RESULTS / "trustfl").exists() and any((RESULTS / "trustfl").glob("*.json"))
                else "Not found locally"
            ),
        },
    ])

    st.dataframe(
        workflow,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Federated learning workflow")

    st.markdown(
        """
        **1. Dataset preparation**

        The project uses NSL-KDD, CIC-IDS2017 and UNSW-NB15.
        Their preprocessing pipelines and feature counts are
        reported separately.

        **2. Client partitioning**

        Federated training data is divided among three clients.
        IID partitions have similar class distributions, while
        non-IID partitions have different distributions.

        **3. Local model training and aggregation**

        The recorded federated experiments use MLP models with
        FedAvg. CIC-IDS2017 also has a centralized Random Forest
        baseline.

        **4. Evaluation**

        Saved experiment metrics and confusion matrices are
        displayed under each dataset's section.

        **5. Reputation-based trust, DP & TLS (TrustFL v2)**

        TrustFL v2 experiments (`results/trustfl/*.json`) implement trust-weighted
        aggregation, malicious client isolation, optional Opacus Differential Privacy,
        and gRPC TLS encryption. See **Trust-Based Aggregation** and the React dashboard's
        **TLS, DP & Reports** tab for live API results.
        """
    )

    st.warning(
        "Federated learning alone does not guarantee privacy. Use DP-protected "
        "TrustFL v2 runs (and inspect epsilon/delta) when formal privacy guarantees are required."
    )


# ============================================================
# 5B. MULTI-THREAT & LIVE PHISHING SCANNER (SHARED FASTAPI)
# ============================================================

elif page == "Multi-Threat & Phishing Scanner":

    st.header("Multi-Threat Detection & Live Phishing Scanner")
    st.caption(
        f"Powered by the shared FastAPI backend ({API_BASE_URL}/api/multi-threat/summary "
        "and /api/analyze/phishing) — identical source of truth to the React dashboard."
    )

    with st.spinner("Loading multi-threat metrics from FastAPI..."):
        mt_summary, mt_err = api_get("/api/multi-threat/summary")

    if mt_err:
        st.error(
            f"Could not load multi-threat metrics from the FastAPI backend: {mt_err}. "
            "Start the backend with: uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        )
    elif not isinstance(mt_summary, dict):
        st.warning("Backend returned an empty multi-threat summary.")
    else:
        # -------- 1. Multiclass IDS (Centralized MLPs — Macro) --------
        st.subheader("1. Multiclass IDS Models (Centralized MLPs — Macro Averaging)")
        st.caption(
            "Task: multiclass (average=macro, OvR FPR). Displayed separately from binary "
            "federated/centralized experiments and binary phishing/malware detectors."
        )
        mc_dict = mt_summary.get("intrusion_multiclass") or {}
        if not mc_dict:
            st.info("No multiclass IDS metrics are available from /api/multi-threat/summary.")
        else:
            mc_rows = []
            for m in mc_dict.values():
                status_parts = [
                    "Real Dataset" if m.get("source") == "real_public_dataset" else str(m.get("source") or "Unknown")
                ]
                if m.get("source_data_present") is False:
                    status_parts.append("Source CSV Missing / Leakage")
                if m.get("confusion_matrix_available") is False:
                    status_parts.append("No Full CM")
                mc_rows.append({
                    "Dataset / Model": f"{m.get('dataset_display')} ({m.get('num_classes')}-class, {m.get('model_type', 'centralized_mlp')}, {m.get('input_features')} feat)",
                    "Test N": m.get("test_records"),
                    "Accuracy": fmt_pct(m.get("accuracy")),
                    "Macro Prec": fmt_pct(m.get("macro_precision")),
                    "Macro Recall": fmt_pct(m.get("macro_recall")),
                    "Macro F1": fmt_pct(m.get("macro_f1")),
                    "Macro FPR (OvR)": fmt_pct(m.get("macro_fpr")),
                    "Normal/Benign FPR (Binary)": fmt_pct(m.get("binary_normal_fpr")),
                    "Data & Status": " | ".join(status_parts),
                })
            st.dataframe(pd.DataFrame(mc_rows), use_container_width=True, hide_index=True)

            mc_keys = list(mc_dict.keys())
            sel_key = st.selectbox(
                "Inspect per-class metrics & reproducibility warnings",
                options=mc_keys,
                format_func=lambda k: f"{mc_dict[k].get('dataset_display', k)} ({mc_dict[k].get('num_classes')}-class)",
            )
            sel = mc_dict[sel_key]
            st.caption(
                f"Task: {sel.get('task_type', 'multiclass')} | Avg: {sel.get('averaging', 'macro')} | "
                f"Model: {sel.get('model_type', 'centralized_mlp')} | "
                f"Eval: {sel.get('evaluation_method') or sel.get('metrics_source') or 'Not available'} | "
                f"Source: {sel.get('source_file', 'results/multi_threat/summary.json')} | "
                f"Train / Test: {sel.get('train_records')} / {sel.get('test_records')} | "
                f"Weighted F1: {fmt_pct(sel.get('weighted_f1'))} | "
                f"Binary Attack Recall: {fmt_pct(sel.get('binary_attack_recall'))}"
            )
            per_class = sel.get("per_class") or {}
            if per_class:
                pc_rows = [
                    {
                        "Class": cls_name,
                        "Precision": fmt_pct(pc.get("precision")),
                        "Recall": fmt_pct(pc.get("recall")),
                        "F1": fmt_pct(pc.get("f1_score")),
                        "OvR FPR": fmt_pct(pc.get("fpr")),
                        "Support": pc.get("support"),
                        "TP": pc.get("tp"),
                        "FP": pc.get("fp"),
                        "FN": pc.get("fn"),
                        "TN": pc.get("tn"),
                    }
                    for cls_name, pc in per_class.items()
                ]
                st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)
            warnings = sel.get("evaluation_warnings") or []
            if warnings:
                st.warning(
                    f"**Reproducibility & Methodology Warnings ({sel.get('dataset_display')}):**\n"
                    + "\n".join(f"- {w}" for w in warnings)
                )

        # -------- 2. Binary Multi-Threat Detectors --------
        st.divider()
        st.subheader("2. Binary Multi-Threat Detectors (Binary Metrics — Not Macro)")
        ph = mt_summary.get("phishing")
        mal = mt_summary.get("malware")
        bin_rows = []
        if isinstance(ph, dict):
            ph_fallback = bool(ph.get("is_fallback")) or ph.get("source") != "real_public_dataset"
            thr_str = fmt_num(ph.get("threshold"), 2)
            if ph.get("threshold_status"):
                thr_str = f"{thr_str} ({ph['threshold_status']})"
            bin_rows.append({
                "Detector": "Phishing URL Detector (binary, pos=Phishing)",
                "Test N": ph.get("test_records"),
                "Accuracy": fmt_pct(ph.get("accuracy")),
                "Precision": fmt_pct(ph.get("precision")),
                "Recall": fmt_pct(ph.get("recall")),
                "F1-Score": fmt_pct(ph.get("f1_score")),
                "Binary FPR": fmt_pct(ph.get("fpr")),
                "Threshold": thr_str,
                "Data Source": "Demo model: synthetic data (Fallback)" if ph_fallback else "Real Public Dataset",
            })
        if isinstance(mal, dict):
            mal_synth = mal.get("source") != "real_public_dataset"
            bin_rows.append({
                "Detector": "Malware Telemetry Detector (binary, pos=Malware)",
                "Test N": mal.get("test_records"),
                "Accuracy": fmt_pct(mal.get("accuracy")),
                "Precision": fmt_pct(mal.get("precision")),
                "Recall": fmt_pct(mal.get("recall")),
                "F1-Score": fmt_pct(mal.get("f1_score")),
                "Binary FPR": fmt_pct(mal.get("fpr")),
                "Threshold": "Not available",
                "Data Source": "Demo model: synthetic data" if mal_synth else "Real Dataset",
            })
        if bin_rows:
            st.dataframe(pd.DataFrame(bin_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No binary phishing/malware detector metrics available.")
        if isinstance(mal, dict) and mal.get("source") != "real_public_dataset":
            st.caption(
                f"Note: Malware Telemetry results are from a synthetic demo baseline "
                f"({mal.get('test_records', 'N/A')} generated rows) and do not represent real-world detection accuracy."
            )

        # -------- 3. Phishing Detection Model Details --------
        st.divider()
        st.subheader("Phishing Detection Model Details")
        if not isinstance(ph, dict):
            st.info("Phishing model metadata is unavailable from the backend.")
        else:
            ph_fallback = bool(ph.get("is_fallback")) or ph.get("source") != "real_public_dataset"
            if ph_fallback:
                st.warning(
                    "Warning: Synthetic Fallback Model Active. The real-dataset phishing model "
                    "is unavailable, so predictions reflect the synthetic demo baseline."
                )
            p1, p2, p3, p4, p5, p6 = st.columns(6)
            p1.metric("Accuracy", fmt_pct(ph.get("accuracy")))
            p2.metric("Precision", fmt_pct(ph.get("precision")))
            p3.metric("Recall", fmt_pct(ph.get("recall")))
            p4.metric("F1-Score", fmt_pct(ph.get("f1_score")))
            p5.metric("False Positive Rate", fmt_pct(ph.get("fpr")))
            p6.metric("ROC-AUC", fmt_num(ph.get("roc_auc"), 4))

            meta_left, meta_right = st.columns(2)
            with meta_left:
                st.markdown("**Model Configuration & Status**")
                st.write(f"- **Threshold:** `{fmt_num(ph.get('threshold'), 2)}` ({ph.get('threshold_status') or 'unspecified'})")
                st.write(f"- **Model Variant:** `{ph.get('model_variant') or 'Not available'}`")
                st.write(f"- **Extractor Version:** `{ph.get('extractor_version') or 'Not available'}`")
                st.write(f"- **Fallback Active:** `{'Yes (Synthetic Fallback)' if ph_fallback else 'No'}` (Backup available: `{ph.get('fallback_available')}`)")
                st.write(f"- **Model Path:** `{ph.get('model_path') or 'Not available'}`")
                st.write(f"- **Metrics Path:** `{ph.get('metrics_path') or 'Not available'}`")
            with meta_right:
                st.markdown("**Dataset Provenance**")
                prov = ph.get("dataset_provenance")
                if isinstance(prov, dict) and prov:
                    for ds_key, ds_info in prov.items():
                        st.write(f"- **{ds_key}**: `{ds_info.get('file', 'Not available')}`")
                        st.caption(f"Labels: {ds_info.get('label_mapping', 'Not available')}")
                        if ds_info.get("columns_used"):
                            st.caption(f"Columns: {', '.join(ds_info['columns_used'])}")
                else:
                    st.write("Not available")

    # -------- 4. Live Phishing URL Scanner --------
    st.divider()
    render_phishing_scanner(
        ph_info=(mt_summary.get("phishing") if isinstance(mt_summary, dict) else None),
        form_key="streamlit_phishing_scan_form",
    )


# ============================================================
# 5C. COMMON CRAWL + TRANCO PHISHING DATASET (SHARED FASTAPI)
# ============================================================

elif page == "Common Crawl + Tranco":

    st.header("Common Crawl + Tranco Legitimate URL Collection (Supplemental)")
    st.caption(
        f"Loaded from the shared FastAPI backend ({API_BASE_URL}/api/multi-threat/phishing/cc-tranco). "
        "Legitimate-only supplemental URL collection — NOT a completed phishing training dataset on its own."
    )

    with st.spinner("Loading Common Crawl + Tranco metadata from FastAPI..."):
        cc_data, cc_err = api_get("/api/multi-threat/phishing/cc-tranco")

    if cc_err:
        st.error(
            f"Could not load Common Crawl + Tranco metadata from FastAPI: {cc_err}. "
            "Start the backend with: uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        )
    elif not isinstance(cc_data, dict):
        st.warning("Backend returned an empty Common Crawl + Tranco payload.")
    else:
        ds = cc_data.get("dataset")
        persisted = cc_data.get("persisted_training") or {}
        active_ph = cc_data.get("active_phishing_model")

        # -------- Status Banner (Honest Persisted vs In-Memory Disclosure) --------
        if persisted.get("status") != "persisted":
            st.warning(
                "**Experiment Persistence Status: Dataset collected & verified on disk; "
                "no trained Common Crawl + Tranco model or saved metrics JSON exists yet.**\n\n"
                + str(persisted.get("note") or "")
            )
        else:
            st.success(
                f"Persisted Common Crawl + Tranco artifacts found: "
                f"{len(persisted.get('model_files') or [])} model(s), "
                f"{len(persisted.get('metrics_files') or [])} metrics file(s)."
            )

        # -------- 1. Dataset Overview & Verification --------
        st.subheader("1. Dataset Identity & Collection Verification")
        if not isinstance(ds, dict):
            st.info(
                "Manifest file `data/phishing/cc_tranco_manifest.json` was not found on disk. "
                "Run `src/multi_threat/collect_cc_tranco.py` to generate it."
            )
        else:
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Legitimate URLs", f"{ds['legitimate_samples']:,}" if isinstance(ds.get("legitimate_samples"), int) else "Not available")
            m2.metric("Phishing URLs", f"{ds['phishing_samples']:,}" if isinstance(ds.get("phishing_samples"), int) else "0")
            m3.metric("Unique Domains", f"{ds['unique_domains']:,}" if isinstance(ds.get("unique_domains"), int) else "Not available")
            m4.metric("WARC Shards", f"{ds.get('shards_queried')}/{ds.get('total_warc_shards_available')}")
            m5.metric("HTTPS Share", fmt_pct(ds.get("https_share")))
            m6.metric("www. Share", fmt_pct(ds.get("has_www_share")))

            if ds.get("within_url_target_range") is False:
                st.info(
                    f"Partial collection (`allow_partial={ds.get('allow_partial')}`): "
                    f"collected **{ds.get('legitimate_samples'):,}** legitimate URLs vs target range "
                    f"**{ds.get('target_min_urls'):,}–{ds.get('target_max_urls'):,}** "
                    f"across **{ds.get('unique_domains'):,}** unique domains (target: {ds.get('target_unique_domains'):,})."
                )

            st.markdown("**Collection Progress & Status**")
            pg1, pg2, pg3 = st.columns(3)
            shards_q = ds.get("shards_queried") or 0
            shards_t = ds.get("total_warc_shards_available") or 1
            urls_n = ds.get("legitimate_samples") or 0
            urls_min = ds.get("target_min_urls") or 1
            doms_n = ds.get("unique_domains") or 0
            doms_t = ds.get("target_unique_domains") or 1
            with pg1:
                st.caption(f"WARC Shards Sampled: **{shards_q} / {shards_t}** ({shards_q / shards_t * 100:.1f}%) · Failed: {ds.get('shards_failed', 0)}")
                st.progress(min(1.0, max(0.0, shards_q / shards_t)))
            with pg2:
                st.caption(f"Min URL Target: **{urls_n:,} / {urls_min:,}** ({urls_n / urls_min * 100:.1f}%)")
                st.progress(min(1.0, max(0.0, urls_n / urls_min)))
            with pg3:
                st.caption(f"Domain Target: **{doms_n:,} / {doms_t:,}** ({doms_n / doms_t * 100:.1f}%)")
                st.progress(min(1.0, max(0.0, doms_n / doms_t)))
            if ds.get("started_at") or ds.get("completed_at"):
                st.caption(f"Collection window (UTC): `{ds.get('started_at') or 'N/A'}` → `{ds.get('completed_at') or 'N/A'}`")

            st.warning(
                "**Why Phishing URLs = 0 (Legitimate-Only Collection — Not a Standalone Training Dataset):**\n\n"
                "- `src/multi_threat/collect_cc_tranco.py` intentionally collects **only `label=0` (legitimate) URLs** "
                "from Tranco-ranked domains in Common Crawl (`subset=warc`, HTTP 200, `text/html`). It was built to add "
                "realistic benign deep-path, subdomain, and query-parameter URLs — **not** to gather phishing URLs.\n"
                "- Because **0 phishing URLs** are included, this CSV **cannot** train a binary phishing classifier by itself "
                "and is **not** labelled as a completed phishing training dataset.\n"
                "- **How to build the next complete training experiment:** pair a cleaned, domain-disjoint copy of "
                "`cc_tranco_legit.csv` with **verified labelled phishing URLs**:\n"
                "  1. **Already on disk (`data/phishing/`):** `PhiUSIIL_Phishing_URL_Dataset.csv` (`label=0` phishing) and "
                "`malicious_phish.csv` (Kaggle `type=phishing`, excluding `defacement` and `malware`).\n"
                "  2. **Additional labelled phishing feeds (for future freshness & diversity):** PhishTank verified feeds, "
                "OpenPhish, or PhishStats — with provenance logging, timestamp/source balancing, deduplication, and "
                "strict domain-grouped train/validation/test splits."
            )

            left_col, right_col = st.columns(2)
            with left_col:
                st.markdown("**Source & Provenance**")
                st.write(f"- **Dataset Name:** {ds.get('name')}")
                st.write(f"- **Sources:** {', '.join(ds.get('sources') or [])}")
                st.write(f"- **Common Crawl ID:** `{ds.get('cc_crawl_id') or 'Not available'}`")
                crawl_meta = ds.get("cc_crawl_meta") or {}
                if crawl_meta.get("from") or crawl_meta.get("to"):
                    st.write(f"- **Crawl Window:** `{crawl_meta.get('from')}` → `{crawl_meta.get('to')}`")
                st.write(f"- **Tranco List ID:** `{ds.get('tranco_list_id') or 'Not available'}` ({ds.get('tranco_permanent_url') or 'N/A'})")
                st.write(f"- **Tranco Pool:** `{ds.get('tranco_pool_size')}` raw → `{ds.get('tranco_domains_after_hygiene')}` after hygiene")
                st.write(f"- **Collector Script:** `{ds.get('collection_script')}`")
            with right_col:
                st.markdown("**Integrity & Sampling Checks**")
                st.write(f"- **CSV Present:** `{ds.get('csv_present')}` (`{ds.get('csv_path')}`)")
                st.write(f"- **CSV SHA-256:** `{str(ds.get('csv_sha256') or 'Not available')[:24]}...`")
                st.write(f"- **DuckDB / Seed / Mode:** `{ds.get('duckdb_version')}` / `{ds.get('random_seed')}` / `{ds.get('shard_sampling_mode')}`")
                st.write(f"- **Private Suffix Excluded:** `{ds.get('exclude_private_suffix')}`")
                st.write(f"- **Max URLs / Domain:** `{ds.get('max_urls_per_domain')}` | **Failed Shards:** `{ds.get('shards_failed')}`")
                st.write(
                    f"- **Duplicates / PDFs / Non-200 / Non-HTML:** "
                    f"`{ds.get('duplicate_canonical_keys')}` / `{ds.get('pdf_urls_found')}` / "
                    f"`{ds.get('non_200_count')}` / `{ds.get('non_html_mime_count')}`"
                )

            # -------- 2. URL Bucket Diversity --------
            st.divider()
            st.subheader("2. URL Structure Diversity & Filtering Summary")
            b_counts = ds.get("bucket_counts") or {}
            b_actual = ds.get("actual_bucket_shares") or {}
            b_target = ds.get("target_bucket_shares") or {}
            b_www = ds.get("bucket_by_has_www") or {}
            if b_counts:
                bucket_rows = [
                    {
                        "URL Bucket": b,
                        "Count": b_counts.get(b, 0),
                        "Actual Share": fmt_pct(b_actual.get(b)),
                        "Target Share": fmt_pct(b_target.get(b)),
                        "non-www": (b_www.get(b) or {}).get("0", 0),
                        "www.": (b_www.get(b) or {}).get("1", 0),
                    }
                    for b in b_counts
                ]
                st.dataframe(pd.DataFrame(bucket_rows), use_container_width=True, hide_index=True)
                st.bar_chart(pd.DataFrame({"Count": b_counts}))

            with st.expander("Filter Counters, Deduplication Stats & Top Suffixes"):
                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown("**Filter Counters**")
                    st.json(ds.get("filter_counters") or {})
                    st.markdown("**Deduplication vs PhiUSIIL + Kaggle**")
                    st.json(ds.get("dedup_source_stats") or {})
                with fc2:
                    st.markdown("**Top TLDs & Multipart Suffixes**")
                    tlds = ds.get("top_tlds_and_multipart_suffixes") or {}
                    if tlds:
                        st.dataframe(
                            pd.DataFrame([{"Suffix": k, "URLs": v} for k, v in tlds.items()]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.write("Not available")

        # -------- 3. Comparison with Source-Balanced Baseline (PhiUSIIL + Kaggle) --------
        st.divider()
        st.subheader("3. Comparison with Active Source-Balanced Baseline (PhiUSIIL + Kaggle)")
        if not isinstance(active_ph, dict):
            st.info("Active source-balanced phishing model metadata is unavailable from FastAPI.")
        else:
            cls_dist = active_ph.get("class_distribution") or {}
            overall_cd = cls_dist.get("overall") or {}
            split_rep = active_ph.get("split_report") or {}
            under_rep = active_ph.get("undersampling_report") or {}
            train_cfg = active_ph.get("training_config") or {}
            ph_fallback = bool(active_ph.get("is_fallback")) or active_ph.get("source") != "real_public_dataset"

            comp_rows = [
                {
                    "Dataset": "PhiUSIIL + Kaggle (Source-Balanced Baseline)",
                    "Legitimate": overall_cd.get("legitimate_0", "Not available"),
                    "Phishing": overall_cd.get("phishing_1", "Not available"),
                    "Unique Domains": split_rep.get("unique_domains_total", "Not available"),
                    "Persisted Model": "No (Fallback Active)" if ph_fallback else "Yes",
                    "Active in Scanner": "Yes (Fallback)" if ph_fallback else "Yes",
                    "Role": "Current live phishing detector (phishing_rf_real_balanced.joblib)",
                },
                {
                    "Dataset": "Common Crawl + Tranco (Legit-Only Supplement)",
                    "Legitimate": ds.get("legitimate_samples") if isinstance(ds, dict) else "Not available",
                    "Phishing": 0 if isinstance(ds, dict) else "Not available",
                    "Unique Domains": ds.get("unique_domains") if isinstance(ds, dict) else "Not available",
                    "Persisted Model": "Yes" if persisted.get("model_present") else "No (Not yet persisted)",
                    "Active in Scanner": "No",
                    "Role": "Diverse real-world legitimate URL supplement (deep paths, subdomains, queries)",
                },
            ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            st.markdown("**Active Source-Balanced Model — Splits, Features & Configuration**")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Outer Train (pre-balance)", f"{split_rep['outer_train_records_before_undersampling']:,}" if isinstance(split_rep.get("outer_train_records_before_undersampling"), int) else "Not available")
            s2.metric("Balanced Train (4 groups)", f"{split_rep['balanced_train_records']:,}" if isinstance(split_rep.get("balanced_train_records"), int) else "Not available")
            s3.metric("Untouched Outer Test", f"{split_rep['test_records']:,}" if isinstance(split_rep.get("test_records"), int) else "Not available")
            s4.metric("Domain Overlap", str(split_rep.get("overlapping_domains_count", "Not available")))

            if under_rep.get("counts_before") or under_rep.get("counts_after"):
                st.caption(
                    f"4-group random undersampling (outer train only; test set untouched): "
                    f"before={under_rep.get('counts_before')} | after={under_rep.get('counts_after')}"
                )

            feat_names = active_ph.get("model_feature_names") or []
            excl_feats = active_ph.get("excluded_model_features") or []
            st.write(f"- **Model Features ({len(feat_names)}):** `{', '.join(feat_names) if feat_names else 'Not available'}`")
            st.write(f"- **Excluded (Advisory-Only):** `{', '.join(excl_feats) if excl_feats else 'None'}`")
            st.write(f"- **Extractor Version:** `{active_ph.get('extractor_version') or 'Not available'}`")
            if train_cfg:
                st.write(
                    f"- **Training Config:** `{train_cfg.get('estimator')}` | "
                    f"`n_estimators={train_cfg.get('n_estimators')}`, "
                    f"`max_depth={train_cfg.get('max_depth')}`, "
                    f"`min_samples_leaf={train_cfg.get('min_samples_leaf')}`, "
                    f"`random_state={train_cfg.get('random_state')}`, "
                    f"`sklearn={train_cfg.get('sklearn_version')}`, "
                    f"`fit={train_cfg.get('fit_duration_seconds')}s`"
                )

            st.markdown("**Active Source-Balanced Model — Held-Out Test Metrics (Binary, pos=Phishing)**")
            t1, t2, t3, t4, t5, t6 = st.columns(6)
            t1.metric("Accuracy", fmt_pct(active_ph.get("accuracy")))
            t2.metric("Precision", fmt_pct(active_ph.get("precision")))
            t3.metric("Recall", fmt_pct(active_ph.get("recall")))
            t4.metric("F1-Score", fmt_pct(active_ph.get("f1_score")))
            t5.metric("False Positive Rate", fmt_pct(active_ph.get("fpr")))
            t6.metric("ROC-AUC", fmt_num(active_ph.get("roc_auc"), 4))
            st.caption(
                f"Decision Threshold: {fmt_num(active_ph.get('threshold'), 2)} ({active_ph.get('threshold_status') or 'unspecified'}) | "
                f"Metrics Source: {active_ph.get('metrics_path') or 'Not available'}"
            )
            show_confusion_matrix(active_ph, "Source-Balanced Phishing RF Confusion Matrix (Untouched Outer Test)")

            per_src = active_ph.get("per_source_test_metrics") or {}
            ref_50 = (active_ph.get("reference_threshold_0_50") or {}).get("test_metrics")
            if per_src or ref_50:
                rows = []
                for src_key, sm in per_src.items():
                    rows.append({
                        "Evaluation View": f"{src_key} (t={fmt_num(active_ph.get('threshold'), 2)} provisional)",
                        "Test N": sm.get("records"),
                        "Accuracy": fmt_pct(sm.get("accuracy")),
                        "Precision": fmt_pct(sm.get("precision")),
                        "Recall": fmt_pct(sm.get("recall")),
                        "F1-Score": fmt_pct(sm.get("f1_score")),
                        "Binary FPR": fmt_pct(sm.get("fpr")),
                        "ROC-AUC": fmt_num(sm.get("roc_auc"), 4),
                    })
                if isinstance(ref_50, dict):
                    rows.append({
                        "Evaluation View": "Overall reference (t=0.50)",
                        "Test N": ref_50.get("records"),
                        "Accuracy": fmt_pct(ref_50.get("accuracy")),
                        "Precision": fmt_pct(ref_50.get("precision")),
                        "Recall": fmt_pct(ref_50.get("recall")),
                        "F1-Score": fmt_pct(ref_50.get("f1_score")),
                        "Binary FPR": fmt_pct(ref_50.get("fpr")),
                        "ROC-AUC": fmt_num(ref_50.get("roc_auc"), 4),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # -------- 4. A/B Experiment Results (Baseline vs CC+Tranco Variants) --------
        st.divider()
        st.subheader("4. A/B Experiment Results (Baseline vs. Common Crawl + Tranco)")
        persisted_exps = persisted.get("experiments") or []
        if not persisted_exps:
            st.info(
                "No persisted Common Crawl + Tranco A/B experiment JSON exists under "
                "`results/multi_threat/` (0 files matching `*tranco*.json`). "
                "Any prior A/B run was executed in-memory only for exploratory evaluation and is "
                "deliberately **not** displayed as a saved/completed model result here."
            )
            st.caption(
                "To publish A/B results into both dashboards automatically, persist the trained "
                "experiment summary (with separate train, validation, and untouched test metrics) "
                "to `results/multi_threat/*tranco*.json`."
            )
        else:
            for exp in persisted_exps:
                st.markdown(f"**Persisted Result:** `{exp.get('path')}`")
                edata = exp.get("data") or {}
                variants = edata.get("variants")
                if isinstance(variants, dict) and variants:
                    st.caption(
                        f"Experiment ID: `{edata.get('experiment_id')}` | "
                        f"Promoted to live scanner: `{edata.get('promoted_to_live_scanner')}` | "
                        f"Production model modified: `{edata.get('active_production_model_modified')}` | "
                        f"All 90%+ targets met: `{edata.get('target_90_plus_all_metrics_met')}`"
                    )
                    ab_rows = []
                    for vname, vdata in variants.items():
                        for split_label, key in (
                            ("Val (t=0.60, PK_val)", None),
                            ("Test (t=0.50, Untouched)", "test_at_0_50"),
                            ("Test (t=0.60, Untouched)", "test_at_0_60"),
                            ("Test (Val Best F1, Untouched)", "test_at_val_best_f1"),
                            ("Test (Val FPR≤10%, Untouched)", "test_at_val_fpr_le_10"),
                        ):
                            if key is None:
                                p = (vdata.get("validation_metrics_at_0_60") or {}).get("pk_val") or {}
                                cc_fpr = ((vdata.get("validation_metrics_at_0_60") or {}).get("cc_val") or {}).get("overall_fpr")
                                thr = 0.60
                            else:
                                bundle = vdata.get(key)
                                if not isinstance(bundle, dict):
                                    continue
                                p = bundle.get("pk_overall") or {}
                                cc_fpr = (bundle.get("cc_tranco_legit_test") or {}).get("overall_fpr")
                                thr = bundle.get("threshold")
                            ab_rows.append({
                                "Variant": vname,
                                "Split / Operating Point": split_label,
                                "Thr": fmt_num(thr, 2),
                                "Accuracy": fmt_pct(p.get("accuracy")),
                                "Precision": fmt_pct(p.get("precision")),
                                "Recall": fmt_pct(p.get("recall")),
                                "F1-Score": fmt_pct(p.get("f1_score")),
                                "PK FPR": fmt_pct(p.get("fpr")),
                                "ROC-AUC": fmt_num(p.get("roc_auc"), 4),
                                "CC+Tranco FPR": fmt_pct(cc_fpr),
                            })
                    if ab_rows:
                        st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)
                with st.expander("View Raw Saved JSON"):
                    st.json(edata, expanded=False)

        # -------- 5. Live Phishing URL Scanner --------
        st.divider()
        render_phishing_scanner(
            ph_info=active_ph,
            form_key="cc_tranco_phishing_scan_form",
        )


# ============================================================
# 6. NSL-KDD EXPERIMENTS
# ============================================================

elif page == "NSL-KDD Experiments":

    st.header("NSL-KDD Experiments")

    st.write(
        "This section displays results from the original "
        "NSL-KDD centralized MLP and federated MLP experiments."
    )

    st.caption(
        "Task: Binary classification (0=Normal, 1=Attack, average=binary) on official "
        "KDDTest+ (22,544 rows, 122 features). Separate from the 5-class centralized MLP "
        "shown under Multi-Threat & Phishing Scanner."
    )

    if nsl_central is None or nsl_federated is None:

        st.warning(
            "One or both NSL-KDD metrics files are missing. "
            "Check results/mlp_centralised_metrics.json and "
            "results/federated_iid_metrics.json."
        )

    else:

        show_metrics_comparison({
            "Centralized MLP": nsl_central,
            "Federated MLP (FedAvg)": nsl_federated,
        })

        left, right = st.columns(2)

        with left:
            show_confusion_matrix(
                nsl_central,
                "Centralized MLP Confusion Matrix",
            )

        with right:
            show_confusion_matrix(
                nsl_federated,
                "Federated MLP Confusion Matrix",
            )

    st.subheader("NSL-KDD experiment details")

    st.markdown(
        """
        - Dataset: NSL-KDD
        - Model: Multilayer Perceptron (MLP)
        - Input features: 122
        - Federated clients: 3
        - Aggregation: Federated Averaging (FedAvg)
        """
    )


# ============================================================
# 7. CIC-IDS2017 EXPERIMENTS
# ============================================================

elif page == "CIC-IDS2017 Experiments":

    st.header("CIC-IDS2017 Experiments")

    st.markdown(
        """
        CIC-IDS2017 experiments use 69 numeric input features
        after preprocessing.

        The task is **binary classification** (`average=binary`, positive class = Attack)
        on `data/cicids2017/processed/test.npz` (147,299 rows, **69 features**).
        This is **separate** from the missing 78-feature `cicids2017_sampled_v1.csv`
        6-class multiclass snapshot (24,403 test rows) shown on Multi-Threat & Phishing Scanner.

        - **Benign (0):** Normal network traffic
        - **Attack (1):** Intrusive or malicious network traffic
        """
    )

    st.subheader("Preprocessed datasets")

    dataset_rows = []

    for name, summary in [
        ("Original training set", cic_train),
        ("Trust training set", cic_trust_train),
        ("Validation set", cic_validation),
        ("Test set", cic_test),
    ]:

        if summary:
            dataset_rows.append({
                "Dataset": name,
                "Records": summary["records"],
                "Features": summary["features"],
                "Benign": summary["benign"],
                "Attacks": summary["attacks"],
                "Attack Rate (%)": summary["attack_rate"] * 100,
            })

    if dataset_rows:

        st.dataframe(
            pd.DataFrame(dataset_rows).style.format({
                "Attack Rate (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("Preprocessed CIC-IDS2017 files are not available.")

    st.subheader("Centralized Random Forest baseline")

    if cic_central:

        show_metric_cards(cic_central)

        show_confusion_matrix(
            cic_central,
            "Centralized Random Forest",
        )

        st.caption(
            "The centralized baseline uses Random Forest. "
            "The federated CIC model uses an MLP, so their comparison "
            "does not isolate the effect of federated learning."
        )

    else:
        st.info(
            "CIC centralized baseline metrics were not found."
        )

    st.subheader("Federated MLP — IID partition")

    if cic_iid:

        show_metric_cards(cic_iid)

        show_confusion_matrix(
            cic_iid,
            "CIC-IDS2017 IID FedAvg",
        )

    else:
        st.info("IID FedAvg metrics are not available.")

    st.subheader("Federated MLP — Non-IID partition")

    if cic_non_iid:

        show_metric_cards(cic_non_iid)

        show_confusion_matrix(
            cic_non_iid,
            "CIC-IDS2017 Non-IID FedAvg",
        )

    else:
        st.info("Non-IID FedAvg metrics are not available.")

    st.subheader("Centralized versus federated results")

    show_metrics_comparison({
        "Centralized Random Forest": cic_central,
        "IID FedAvg MLP": cic_iid,
        "Non-IID FedAvg MLP": cic_non_iid,
    })


# ============================================================
# 8. UNSW-NB15 EXPERIMENTS
# ============================================================

elif page == "UNSW-NB15 Experiments":

    st.header("UNSW-NB15 Experiments")

    st.markdown(
        """
        This section presents centralized and federated
        intrusion detection experiments using the UNSW-NB15 dataset.

        The dataset is preprocessed into 194 input features.
        Federated training uses three IID clients and the
        FedAvg aggregation algorithm.

        The classification task is **binary** (`average=binary`, positive class = Attack)
        on `testing-set` (82,332 rows, 194 features). Separate from the 10-class centralized MLP
        shown on **Multi-Threat & Phishing Scanner**.

        - **Normal (0):** Normal network traffic
        - **Attack (1):** Attack traffic
        """
    )

    # ---------------- DATASET INFORMATION ----------------

    st.subheader("Dataset information")

    dataset_columns = st.columns(2)

    for column, label, summary in [
        (dataset_columns[0], "Training dataset", unsw_train),
        (dataset_columns[1], "Testing dataset", unsw_test),
    ]:

        with column:

            st.markdown(f"**{label}**")

            if summary:

                st.metric(
                    "Records",
                    f"{summary['records']:,}",
                )

                st.metric(
                    "Input features",
                    summary["features"],
                )

                st.metric(
                    "Normal records",
                    f"{summary['benign']:,}",
                )

                st.metric(
                    "Attack records",
                    f"{summary['attacks']:,}",
                )

                st.metric(
                    "Attack rate",
                    f"{summary['attack_rate']:.2%}",
                )

            else:
                st.warning("Dataset file not found.")

    st.divider()

    # ---------------- CLIENT PARTITION ----------------

    st.subheader("Three-client IID data distribution")

    if unsw_partition is not None:

        st.dataframe(
            unsw_partition.style.format({
                "Attack Rate (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            unsw_partition.set_index("Client")[
                ["Benign", "Attacks"]
            ]
        )

    else:
        st.info("UNSW-NB15 partition file is not available.")

    st.divider()

    # ---------------- FEDERATED MLP ----------------

    st.subheader("Federated MLP — FedAvg")

    if unsw_federated:

        show_metric_cards(unsw_federated)

        show_confusion_matrix(
            unsw_federated,
            "UNSW-NB15 Federated MLP Confusion Matrix",
        )

    else:
        st.info(
            "Federated UNSW-NB15 metrics are not available."
        )

    st.divider()

    # ---------------- CENTRALIZED MLP ----------------

    st.subheader("Centralized MLP")

    if unsw_central:

        show_metric_cards(unsw_central)

        show_confusion_matrix(
            unsw_central,
            "UNSW-NB15 Centralized MLP Confusion Matrix",
        )

    else:
        st.info(
            "Centralized UNSW-NB15 metrics are not available."
        )

    st.divider()

    # ---------------- COMPARISON ----------------

    st.subheader("Centralized vs Federated comparison")

    if unsw_central and unsw_federated:

        show_metrics_comparison({
            "Centralized MLP": unsw_central,
            "Federated MLP (FedAvg)": unsw_federated,
        })

        st.markdown("**Performance difference**")

        metric_columns = st.columns(4)

        metric_keys = [
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-score", "f1_score"),
        ]

        for column, (label, key) in zip(
            metric_columns,
            metric_keys,
        ):

            difference = (
                float(unsw_federated[key])
                - float(unsw_central[key])
            )

            column.metric(
                f"Federated - Centralized {label}",
                f"{difference * 100:+.2f} percentage points",
            )

    else:

        st.info(
            "Both centralized and federated metrics are required "
            "for comparison."
        )

    st.divider()

    # ---------------- TRAINING CONFIGURATION ----------------

    st.subheader("Federated training configuration")

    configuration = pd.DataFrame([
        {"Parameter": "Dataset", "Value": "UNSW-NB15"},
        {"Parameter": "Model", "Value": "MLP"},
        {"Parameter": "Input features", "Value": "194"},
        {"Parameter": "Federated clients", "Value": "3"},
        {"Parameter": "Data distribution", "Value": "IID"},
        {"Parameter": "Aggregation algorithm", "Value": "FedAvg"},
        {"Parameter": "Communication rounds", "Value": "20"},
        {"Parameter": "Local epochs per round", "Value": "2"},
        {"Parameter": "Batch size", "Value": "256"},
        {"Parameter": "Learning rate", "Value": "0.001"},
    ])

    st.dataframe(
        configuration,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "The centralized experiment used 6 epochs. "
        "The federated experiment used 20 communication rounds "
        "with 2 local epochs per client per round. "
        "Their training schedules are different."
    )

    st.subheader("Saved comparison report")

    if unsw_comparison:

        st.success(
            "UNSW-NB15 centralized and federated comparison "
            "report is available."
        )

        with st.expander("View comparison JSON"):

            st.json(unsw_comparison)

    else:

        st.info(
            "UNSW-NB15 comparison JSON file is not available."
        )


# ============================================================
# 9. IID VS NON-IID
# ============================================================

elif page == "IID vs Non-IID":

    st.header("IID vs Non-IID Federated Learning")

    st.markdown(
        """
        IID means clients have similar data distributions.

        Non-IID means client data distributions differ.
        This can make federated training more challenging because
        clients may learn from substantially different local datasets.
        """
    )

    st.subheader("Trust-specific IID partition")

    if trust_iid_partition is not None:

        st.dataframe(
            trust_iid_partition.style.format({
                "Attack Rate (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            trust_iid_partition.set_index("Client")[
                ["Benign", "Attacks"]
            ]
        )

    else:
        st.info("Trust-specific IID partition file not found.")

    st.subheader("Trust-specific Non-IID partition")

    if trust_non_iid_partition is not None:

        st.dataframe(
            trust_non_iid_partition.style.format({
                "Attack Rate (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            trust_non_iid_partition.set_index("Client")[
                ["Benign", "Attacks"]
            ]
        )

    else:
        st.info("Trust-specific non-IID partition file not found.")

    st.subheader("Completed CIC FedAvg performance")

    if cic_iid and cic_non_iid:

        show_metrics_comparison({
            "IID FedAvg": cic_iid,
            "Non-IID FedAvg": cic_non_iid,
        })

        st.caption(
            "These metrics come from the completed CIC-IDS2017 "
            "FedAvg experiments using the original training split. "
            "They are separate from the trust-specific partitions."
        )

    else:

        st.info(
            "Both IID and non-IID metrics are required for comparison."
        )

    st.warning(
        "The trust-specific partitions use train_trust.npz. "
        "The earlier FedAvg models were trained using the original "
        "train.npz partitions. Do not treat these as the same experiment."
    )


# ============================================================
# 10. TRUST-BASED AGGREGATION
# ============================================================

elif page == "Trust-Based Aggregation":

    st.header("Reputation-Based Trust Aggregation")

    st.markdown(
        """
        The proposed extension evaluates the reliability of client
        model updates using a shared validation dataset.

        Instead of assigning weights only according to client
        dataset sizes, the server will also consider client model
        performance when aggregating the returned model parameters.
        """
    )

    st.info(
        "TrustFL v2 runs under results/trustfl/ implement reputation-based trust weighting, "
        "malicious client isolation, TLS encryption, and optional Opacus Differential Privacy. "
        "Legacy CIC-IDS2017 trust files also exist under results/cicids2017/."
    )

    with st.spinner("Loading live TrustFL v2 runs from FastAPI..."):
        exp_resp, exp_err = api_get("/api/experiments")
    if exp_err:
        st.warning(f"Could not load live TrustFL v2 experiments from FastAPI: {exp_err}")
    elif isinstance(exp_resp, dict):
        tfl_runs = [
            e for e in (exp_resp.get("experiments") or [])
            if e.get("group") == "trustfl_v2"
        ]
        st.subheader(f"Completed TrustFL v2 Runs ({len(tfl_runs)}) — Binary (pos=Attack)")
        if tfl_runs:
            rows = [
                {
                    "Experiment": e.get("experiment"),
                    "Dataset": e.get("dataset_display"),
                    "Partition": e.get("partition"),
                    "Defense": e.get("defense"),
                    "DP": "Yes" if e.get("dp_enabled") else "No",
                    "TLS": "Yes" if e.get("tls_enabled") else "No",
                    "Accuracy": fmt_pct((e.get("test_metrics") or {}).get("accuracy")),
                    "F1 (Binary)": fmt_pct((e.get("test_metrics") or {}).get("f1_score")),
                    "Binary FPR": fmt_pct((e.get("test_metrics") or {}).get("fpr")),
                    "Isolated": ", ".join(f"C{c}" for c in (e.get("quarantined_clients") or [])) or "None",
                }
                for e in tfl_runs
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No TrustFL v2 runs returned by /api/experiments.")

    st.subheader("Trust experiment datasets")

    a, b, c = st.columns(3)

    a.metric(
        "Trust training records",
        f"{cic_trust_train['records']:,}"
        if cic_trust_train else "N/A",
    )

    b.metric(
        "Validation records",
        f"{cic_validation['records']:,}"
        if cic_validation else "N/A",
    )

    c.metric(
        "Validation features",
        str(cic_validation["features"])
        if cic_validation else "N/A",
    )

    st.subheader("Proposed trust calculation")

    st.latex(
        r"T_i^{current}=0.5F1_i+0.5Recall_i"
    )

    st.write(
        "The proposed trust score combines validation F1-score "
        "and attack recall with equal weights."
    )

    st.latex(
        r"T_i^{new}=0.7T_i^{previous}+0.3T_i^{current}"
    )

    st.write(
        "Reputation smoothing combines 70% of the previous trust "
        "score and 30% of the current score."
    )

    st.latex(
        r"w_i\propto T_i\times n_i"
    )

    st.write(
        "The proposed aggregation weight combines a client's "
        "trust score with its number of training examples, "
        "then normalizes the weights."
    )

    st.subheader("Planned trust-aware workflow")

    steps = pd.DataFrame([
        {
            "Step": 1,
            "Operation": "Initialize client models",
            "Status": "Pending for CIC trust experiment",
        },
        {
            "Step": 2,
            "Operation": "Train each model locally",
            "Status": "Existing FedAvg training implemented",
        },
        {
            "Step": 3,
            "Operation": "Evaluate returned models on shared validation data",
            "Status": "Pending",
        },
        {
            "Step": 4,
            "Operation": "Calculate and smooth trust scores",
            "Status": "Pending",
        },
        {
            "Step": 5,
            "Operation": "Aggregate using trust-weighted contributions",
            "Status": "Pending",
        },
        {
            "Step": 6,
            "Operation": "Evaluate final global model on test data",
            "Status": "Pending for trust model",
        },
    ])

    st.dataframe(
        steps,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "Validation performance is a reliability signal, not proof "
        "that a client is honest. Adversarial or poisoned-client "
        "experiments are needed to evaluate resistance to attacks."
    )


# ============================================================
# 11. TRAINING HISTORIES
# ============================================================

elif page == "Training Histories":

    st.header("Federated Training Histories")

    st.markdown(
        """
        The history files record information saved during the
        federated training process. Their contents depend on
        the history format used by the corresponding script.
        """
    )

    show_history(
        "fl_history_iid.json",
        "NSL-KDD IID FedAvg History",
    )

    show_history(
        "cicids2017/fedavg_history_iid.json",
        "CIC-IDS2017 IID FedAvg History",
    )

    show_history(
        "cicids2017/fedavg_history_non_iid.json",
        "CIC-IDS2017 Non-IID FedAvg History",
    )

    show_history(
        "unsw_fl_history_iid.json",
        "UNSW-NB15 IID FedAvg History",
    )

    show_history(
        "trust_history.json",
        "Existing NSL-KDD Trust History, if available",
    )


# ============================================================
# 12. IMPLEMENTATION STATUS AND ARTIFACTS
# ============================================================

elif page == "Files and Implementation Status":

    st.header("Implementation Status")

    status_rows = [

        # NSL-KDD
        {
            "Component": "NSL-KDD centralized MLP",
            "Status": (
                "Results available"
                if nsl_central else "Metrics file missing"
            ),
        },
        {
            "Component": "NSL-KDD federated MLP",
            "Status": (
                "Results available"
                if nsl_federated else "Metrics file missing"
            ),
        },

        # CIC-IDS2017
        {
            "Component": "CIC-IDS2017 preprocessing",
            "Status": (
                "Processed datasets available"
                if cic_train and cic_test else "Check dataset files"
            ),
        },
        {
            "Component": "CIC centralized Random Forest",
            "Status": (
                "Results available"
                if cic_central else "Metrics file missing"
            ),
        },
        {
            "Component": "CIC IID FedAvg",
            "Status": (
                "Results available"
                if cic_iid else "Metrics file missing"
            ),
        },
        {
            "Component": "CIC Non-IID FedAvg",
            "Status": (
                "Results available"
                if cic_non_iid else "Metrics file missing"
            ),
        },
        {
            "Component": "Trust validation split",
            "Status": (
                "Created"
                if cic_validation else "Not found"
            ),
        },
        {
            "Component": "Trust-specific IID partition",
            "Status": (
                "Created"
                if trust_iid_partition is not None else "Not found"
            ),
        },
        {
            "Component": "Trust-specific Non-IID partition",
            "Status": (
                "Created"
                if trust_non_iid_partition is not None else "Not found"
            ),
        },

        # UNSW-NB15
        {
            "Component": "UNSW-NB15 preprocessing",
            "Status": (
                "Completed"
                if unsw_train and unsw_test
                else "Dataset files missing"
            ),
        },
        {
            "Component": "UNSW-NB15 three-client IID partition",
            "Status": (
                "Completed"
                if unsw_partition is not None
                else "Partition file missing"
            ),
        },
        {
            "Component": "UNSW-NB15 centralized MLP",
            "Status": (
                "Results available"
                if unsw_central else "Metrics file missing"
            ),
        },
        {
            "Component": "UNSW-NB15 federated MLP (FedAvg)",
            "Status": (
                "Results available"
                if unsw_federated else "Metrics file missing"
            ),
        },
        {
            "Component": "UNSW-NB15 model comparison",
            "Status": (
                "Completed"
                if unsw_comparison else "Comparison file missing"
            ),
        },

        # TrustFL v2 & Multi-Threat modules
        {
            "Component": "CIC trust-aware server/client (legacy)",
            "Status": (
                "Results available (results/cicids2017/trust_*.json)"
                if (RESULTS / "cicids2017" / "trust_honest_iid_metrics.json").exists()
                else "Metrics file missing"
            ),
        },
        {
            "Component": "Reputation-based trust aggregation (TrustFL v2)",
            "Status": (
                "Implemented (results/trustfl/*.json)"
                if (RESULTS / "trustfl").exists() and any((RESULTS / "trustfl").glob("*.json"))
                else "Not found"
            ),
        },
        {
            "Component": "Adversarial client evaluation (label_flip / noise / scaling)",
            "Status": (
                "Results available (results/trustfl/)"
                if (RESULTS / "trustfl").exists() and (
                    any((RESULTS / "trustfl").glob("*attack*.json"))
                    or any((RESULTS / "trustfl").glob("*label_flip*.json"))
                )
                else "Not found"
            ),
        },
        {
            "Component": "Formal differential privacy (Opacus RDP)",
            "Status": (
                "Results available (DP-enabled runs in results/trustfl/)"
                if (RESULTS / "trustfl").exists() and any((RESULTS / "trustfl").glob("*_dp_*.json"))
                else "Not found"
            ),
        },
        {
            "Component": "Real-dataset phishing detector",
            "Status": (
                "Candidate model present (phishing_rf_real_balanced.joblib)"
                if (MODELS / "multi_threat" / "phishing_rf_real_balanced.joblib").exists()
                else "Synthetic fallback only"
            ),
        },
    ]

    st.dataframe(
        pd.DataFrame(status_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Expected project artifacts")

    artifact_paths = [

        # NSL-KDD
        "src/model.py",
        "src/fl_common.py",
        "src/fl_client.py",
        "src/fl_server.py",
        "src/train_mlp.py",

        # CIC-IDS2017
        "src/cicids2017_preprocessing.py",
        "src/cicids2017_partition.py",
        "src/train_cicids2017_baseline.py",
        "src/cicids2017_fl_common.py",
        "src/cicids2017_fl_client.py",
        "src/cicids2017_fl_server.py",
        "src/evaluate_cicids2017_federated.py",
        "src/cicids2017_create_validation.py",
        "src/cicids2017_trust_partition.py",

        "data/cicids2017/processed/train.npz",
        "data/cicids2017/processed/test.npz",
        "data/cicids2017/processed/train_trust.npz",
        "data/cicids2017/processed/validation.npz",
        "data/cicids2017/processed/trust_partition_iid.npz",
        "data/cicids2017/processed/trust_partition_non_iid.npz",

        "models/cicids2017/centralized_random_forest.joblib",
        "models/cicids2017/fedavg_iid.pt",
        "models/cicids2017/fedavg_non_iid.pt",

        "results/cicids2017/centralized_baseline_metrics.json",
        "results/cicids2017/fedavg_iid_metrics.json",
        "results/cicids2017/fedavg_non_iid_metrics.json",
        "results/cicids2017/fedavg_history_iid.json",
        "results/cicids2017/fedavg_history_non_iid.json",

        # UNSW-NB15
        "src/unsw_preprocessing.py",
        "src/unsw_partition.py",
        "src/unsw_fl_common.py",
        "src/unsw_fl_client.py",
        "src/unsw_fl_server.py",
        "src/unsw_evaluate.py",
        "src/unsw_centralized.py",
        "src/unsw_compare.py",

        "data/unsw_nb15/processed/train.npz",
        "data/unsw_nb15/processed/test.npz",
        "data/unsw_nb15/processed/partition_iid.npz",
        "data/unsw_nb15/processed/preprocessor.joblib",
        "data/unsw_nb15/processed/feature_names.joblib",

        "models/unsw_federated_iid.pt",
        "models/unsw_centralized.pt",

        "results/unsw_fl_history_iid.json",
        "results/unsw_federated_metrics.json",
        "results/unsw_centralized_metrics.json",
        "results/unsw_model_comparison.json",
    ]

    artifact_frame = pd.DataFrame([
        {
            "Project File": relative_path,
            "Exists": (ROOT / relative_path).exists(),
        }
        for relative_path in artifact_paths
    ])

    st.dataframe(
        artifact_frame,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "File existence is checked on the local project folder. "
        "A file existing does not by itself establish that its "
        "contents or experiment are correct."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Academic research prototype | Federated Intrusion Detection | "
    "NSL-KDD, CIC-IDS2017 and UNSW-NB15"
)
