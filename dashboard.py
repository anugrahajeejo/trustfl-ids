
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

st.sidebar.write("**NSL-KDD input features:** 122")
st.sidebar.write("**CIC-IDS2017 input features:** 69")
st.sidebar.write("**UNSW-NB15 input features:** 194")

st.sidebar.write("**Federated clients:** 3")
st.sidebar.write("**CIC FedAvg rounds:** 10")
st.sidebar.write("**UNSW FedAvg rounds:** 20")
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
        "Trust-based aggregation is under development. "
        "The completed FedAvg experiments are shown separately "
        "from the trust-specific data preparation."
    )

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

        **5. Proposed trust extension**

        The trust-aware server/client implementation and
        adversarial evaluation remain under development.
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

        The task is binary classification:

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

        The classification task is binary:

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
        "The trust-specific validation split and partitions have "
        "been created. The trust-aware CIC server/client implementation "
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

        # Planned modules
        {
            "Component": "CIC trust-aware server and client",
            "Status": "Pending implementation",
        },
        {
            "Component": "Reputation-based trust aggregation",
            "Status": "Pending implementation and evaluation",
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
