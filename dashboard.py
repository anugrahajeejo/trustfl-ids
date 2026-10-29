import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. PROJECT PATHS AND PAGE CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

CIC_DATA = ROOT / "data" / "cicids2017" / "processed"
NSL_DATA = ROOT / "data" / "processed"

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


def load_partition_summary(path):
    """
    Load a project-generated partition file.

    allow_pickle=True is needed because the project's saved
    client_indices array uses NumPy object arrays.
    Only load your own trusted partition files.
    """
    if not path.exists():
        return None

    try:
        with np.load(path, allow_pickle=True) as data:
            client_indices = data["client_indices"]

            partitions = [
                np.asarray(indices, dtype=np.int64)
                for indices in client_indices
            ]

        train_summary = load_npz_summary(
            CIC_DATA / "train_trust.npz"
        )

        if train_summary is None:
            return None

        with np.load(CIC_DATA / "train_trust.npz") as data:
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


def metric_value(metrics, key, default=None):
    """Safely read a metric from a JSON dictionary."""
    if not isinstance(metrics, dict):
        return default

    return metrics.get(key, default)


def show_metric_cards(metrics, labels=None):
    """Display four common binary classification metrics."""
    if not isinstance(metrics, dict):
        st.info("Metrics file is not available yet.")
        return

    labels = labels or [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1_score"),
    ]

    columns = st.columns(len(labels))

    for column, (label, key) in zip(columns, labels):
        value = metric_value(metrics, key)

        if value is None:
            column.metric(label, "N/A")
        else:
            column.metric(label, f"{float(value):.2%}")


def show_confusion_matrix(metrics, title):
    """Display a confusion matrix when the results file contains one."""
    if not isinstance(metrics, dict):
        st.info(f"{title}: metrics are not available.")
        return

    matrix = metrics.get("confusion_matrix")

    if matrix is None:
        st.info(f"{title}: confusion matrix not found in the results file.")
        return

    try:
        matrix = np.asarray(matrix, dtype=int)

        if matrix.shape != (2, 2):
            st.warning(f"{title}: expected a 2 × 2 confusion matrix.")
            return

        frame = pd.DataFrame(
            matrix,
            index=["Actual Benign", "Actual Attack"],
            columns=["Predicted Benign", "Predicted Attack"],
        )

        st.subheader(title)
        st.dataframe(frame, use_container_width=True)

        tn, fp = matrix[0]
        fn, tp = matrix[1]

        a, b, c, d = st.columns(4)
        a.metric("True Negatives", f"{tn:,}")
        b.metric("False Positives", f"{fp:,}")
        c.metric("False Negatives", f"{fn:,}")
        d.metric("True Positives", f"{tp:,}")

    except (ValueError, TypeError):
        st.warning(f"{title}: could not display the confusion matrix.")


def show_metrics_comparison(models):
    """Compare available metrics from multiple experiments."""
    metric_keys = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1_score"),
    ]

    rows = []

    for model_name, metrics in models.items():
        if not isinstance(metrics, dict):
            continue

        row = {"Experiment": model_name}

        for label, key in metric_keys:
            value = metrics.get(key)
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
        frame.style.format("{:.2f}%"),
        use_container_width=True,
    )

    st.bar_chart(frame)


def show_history(filename, title):
    """Display round-by-round history when its format is supported."""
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
        # Support common history formats.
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
# 3. LOAD EXISTING EXPERIMENT RESULTS
# ============================================================

# NSL-KDD
nsl_central = load_metrics("mlp_centralised_metrics.json")
nsl_federated = load_metrics("federated_iid_metrics.json")
nsl_preprocessing = load_json(RESULTS / "preprocessing_summary.json")

# CIC-IDS2017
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

# CIC-IDS2017 datasets
cic_train = load_npz_summary(CIC_DATA / "train.npz")
cic_test = load_npz_summary(CIC_DATA / "test.npz")
cic_trust_train = load_npz_summary(
    CIC_DATA / "train_trust.npz"
)
cic_validation = load_npz_summary(
    CIC_DATA / "validation.npz"
)

# Trust-specific partitions
trust_iid_partition = load_partition_summary(
    CIC_DATA / "trust_partition_iid.npz"
)

trust_non_iid_partition = load_partition_summary(
    CIC_DATA / "trust_partition_non_iid.npz"
)

# ============================================================
# 4. SIDEBAR
# ============================================================

st.sidebar.title("Project Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "NSL-KDD Experiments",
        "CIC-IDS2017 Experiments",
        "IID vs Non-IID",
        "Trust-Based Aggregation",
        "Training Histories",
        "Files and Implementation Status",
    ],
)

st.sidebar.divider()

st.sidebar.write("**Datasets:** NSL-KDD + CIC-IDS2017")
st.sidebar.write("**NSL-KDD input features:** 122")
st.sidebar.write("**CIC-IDS2017 input features:** 69")
st.sidebar.write("**Federated clients:** 3")
st.sidebar.write("**CIC FedAvg rounds:** 10")
st.sidebar.write("**Aggregation:** FedAvg")

st.sidebar.caption(
    "Results are read from local project files. "
    "Missing files are not replaced with invented measurements."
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

        The experiments include NSL-KDD and CIC-IDS2017. The CIC
        experiments include a centralized Random Forest baseline,
        federated MLP training with FedAvg, and IID/non-IID data
        distribution experiments.

        A reputation-based trust aggregation method is the planned
        extension for evaluating client models and weighting their
        contributions to the global model.
        """
    )

    st.info(
        "Trust-based aggregation is under development. "
        "The completed FedAvg experiments are shown separately "
        "from the trust-specific data preparation."
    )

    st.subheader("Project at a glance")

    a, b, c, d = st.columns(4)
    a.metric("Datasets", "2")
    b.metric("Federated clients", "3")
    c.metric("NSL-KDD features", "122")
    d.metric("CIC-IDS2017 features", "69")

    st.subheader("NSL-KDD: dataset and model results")
    if nsl_preprocessing:
        st.json(nsl_preprocessing, expanded=False)
    else:
        st.caption("NSL-KDD preprocessing summary file was not found.")

    if nsl_central and nsl_federated:
        show_metrics_comparison({
            "NSL-KDD Centralized MLP": nsl_central,
            "NSL-KDD Federated MLP (FedAvg)": nsl_federated,
        })
    else:
        st.info("NSL-KDD metric files are not available.")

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
                st.metric("Attack rate", f"{summary['attack_rate']:.2%}")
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

    st.subheader("Implemented workflow")

    workflow = pd.DataFrame([
        {
            "Stage": 1,
            "Component": "Dataset preprocessing",
            "Status": "Implemented",
        },
        {
            "Stage": 2,
            "Component": "Centralized baseline",
            "Status": "Implemented",
        },
        {
            "Stage": 3,
            "Component": "IID and non-IID partitions",
            "Status": "Implemented",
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
            "Component": "Trust-aware aggregation",
            "Status": "Pending implementation and evaluation",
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

        The project uses two datasets: NSL-KDD and CIC-IDS2017.
        Their preprocessing pipelines and feature counts are reported
        separately in their experiment sections.

        **2. Client partitioning**

        Federated training data is divided among three clients. IID
        partitions have similar class distributions, while non-IID
        partitions have different distributions.

        **3. Local model training and aggregation**

        The recorded experiments use MLP models with FedAvg for
        federated training. CIC-IDS2017 also has a centralized
        Random Forest baseline.

        **4. Evaluation**

        The saved experiment metrics and confusion matrices are shown
        under each dataset's section. Comparisons should account for
        differences in datasets and model architectures.

        **5. Proposed trust extension**

        The trust-aware CIC-IDS2017 server/client and adversarial
        evaluation remain pending implementation and validation.
        """
    )

    st.warning(
        "Federated learning does not automatically guarantee "
        "privacy. A formal privacy mechanism or secure aggregation "
        "must be implemented and evaluated separately."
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
        - Input features: 122, as configured in the existing
          NSL-KDD pipeline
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
        after preprocessing. The task is binary classification:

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
# 8. IID VS NON-IID
# ============================================================

elif page == "IID vs Non-IID":

    st.header("IID vs Non-IID Federated Learning")

    st.markdown(
        """
        IID means clients have similar data distributions.

        Non-IID means client data distributions differ. This can
        make federated training more challenging because clients
        may learn from substantially different local datasets.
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

    st.subheader("Completed FedAvg performance")

    if cic_iid and cic_non_iid:
        show_metrics_comparison({
            "IID FedAvg": cic_iid,
            "Non-IID FedAvg": cic_non_iid,
        })

        st.caption(
            "These metrics come from the completed FedAvg experiments "
            "using the original CIC training split. They are separate "
            "from the new trust-specific partitions."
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
# 9. TRUST-BASED AGGREGATION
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
        "The trust-specific validation split and partitions have been "
        "created. The trust-aware CIC server/client implementation "
        "and its experimental results are not yet confirmed complete."
    )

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
        "The current trust score combines validation F1-score "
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
        r"w_i\\propto T_i\\times n_i"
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
# 10. TRAINING HISTORIES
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
        "trust_history.json",
        "Existing NSL-KDD Trust History, if available",
    )


# ============================================================
# 11. IMPLEMENTATION STATUS AND ARTIFACTS
# ============================================================

elif page == "Files and Implementation Status":

    st.header("Implementation Status")

    status_rows = [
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
        {
            "Component": "CIC trust-aware server and client",
            "Status": "Pending implementation",
        },
        {
            "Component": "Adversarial client evaluation",
            "Status": "Pending",
        },
        {
            "Component": "Formal differential privacy",
            "Status": "Not implemented in the confirmed workflow",
        },
    ]

    st.dataframe(
        pd.DataFrame(status_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Expected project artifacts")

    artifact_paths = [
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
# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "Academic research prototype | Federated Intrusion Detection | "
    "NSL-KDD and CIC-IDS2017"
)