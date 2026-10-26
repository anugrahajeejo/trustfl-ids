
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Federated IDS | Project Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("AI-Based Privacy-Preserving Federated IDS")
st.caption(
    "NSL-KDD • Intrusion Detection • Federated Learning with FedAvg"
)

st.info(
    "Research prototype: this dashboard displays saved experimental results. "
    "Reputation-based trust aggregation is not yet implemented."
)


def load_metrics(filename):
    path = RESULTS / filename
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        return json.load(file)


central = load_metrics("mlp_centralised_metrics.json")
federated = load_metrics("federated_iid_metrics.json")

if central is None or federated is None:
    st.error("A metrics JSON file is missing from the results/ directory.")
    st.stop()

# Sidebar
st.sidebar.header("Project Information")
st.sidebar.write("**Dataset:** NSL-KDD")
st.sidebar.write("**Clients:** 3")
st.sidebar.write("**Aggregation:** Federated Averaging (FedAvg)")
st.sidebar.write("**Federated rounds:** 20")
st.sidebar.write("**Task:** Binusion classification")
st.sidebar.divider()
st.sidebar.caption("Metrics loaded from the project's results/ directory.")

# Dataset and system overview
st.header("1. System Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test Records", f"{federated.get('test_records', 22544):,}")
c2.metric("Input Features", "122")
c3.metric("Federated Clients", "3")
c4.metric("Federated Rounds", "20")

with st.expander("How the federated workflow works"):
    st.markdown(
        """
        1. The NSL-KDD training data is partitioned among three clients.
        2. Each client trains a local copy of the MLP model.
        3. Clients send model parameters to the server rather than their
           raw training records.
        4. FedAvg aggregates the client model parameters into a global model.
        5. The saved global model is evaluated on the test dataset.
        """
    )
    st.warning(
        "Federated learning reduces the need to share raw records, but it "
        "does not by itself guarantee privacy. Formal privacy protections "
        "such as differential privacy or secure aggregation are separate."
    )

# Model comparison
st.header("2. Model Performance")
st.caption("Both models are evaluated using the saved NSL-KDD test results.")

metrics = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-score", "f1_score"),
]

comparison = pd.DataFrame(
    {
        "Metric": [label for label, _ in metrics],
        "Centralized MLP (%)": [
            central[key] * 100 for _, key in metrics
        ],
        "Federated MLP (FedAvg) (%)": [
            federated[key] * 100 for _, key in metrics
        ],
    }
)

st.dataframe(
    comparison.style.format(
        {
            "Centralized MLP (%)": "{:.2f}",
            "Federated MLP (FedAvg) (%)": "{:.2f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

chart_data = comparison.set_index("Metric")
st.bar_chart(chart_data)

# Metric cards
st.subheader("Federated Model — Key Metrics")
a, b, c, d = st.columns(4)
a.metric("Accuracy", f"{federated['accuracy']:.2%}")
b.metric("Precision", f"{federated['precision']:.2%}")
c.metric("Recall", f"{federated['recall']:.2%}")
d.metric("F1-score", f"{federated['f1_score']:.2%}")

st.caption(
    "Accuracy = correct predictions overall. Precision = proportion of "
    "predicted aacks that are attacks. Recall = proportion of actual "
    "attacks detected. F1-score balances precision and recall."
)

st.warning(
    "The centralized model uses 20 centralized epochs, whereas the "
    "federated model uses 20 communication rounds with one local epoch "
    "per client per round. This is not a perfectly controlled comparison."
)

# Confusion matrices
st.header("3. Confusion Matrices")
left, right = st.columns(2)


def show_confusion_matrix(container, title, values):
    matrix = pd.DataFrame(
        values,
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"],
    )
    with container:
        st.subheader(title)
        st.dataframe(matrix, use_container_width=True)
        tn, fp = values[0]
        fn, tp = values[1]
        st.write(f"True negatives: **{tn:,}**")
        st.write(f"False positives: **{fp:,}**")
        st.write(f"False negatives: **{fn:,}**")
        st.write(f"True positives: **{tp:,}**")


show_confusion_matrix(
    left, "Centralized MLP", central["confusion_matrix"]
)
show_confusion_matrix(
    right, "Federated MLP (FedAvg)", federated["confusion_matrix"]
)

# Research contribution status
st.header("4. Proposed Trust-Based Contribution")

st.markdown(
    """
    The intended research extension is reputation-based trust aggregation:
    assessing client reliability and using trust scores to influence how
    client updates contribute to the global model.
    """
)

st.dataframe(
    pd.DataFrame(
        [
            {
                "Component": "Data preprocessing",
                "Status": "Implemented",
            },
            {
                "Component": "Centralized MLP baseline",
                "Status": "Implemented",
            },
            {
                "Component": "Three-client FedAvg",
                "Status": "Implemented",
            },
            {
                "Component": "Federated model evaluation",
                "Status": "Implemented",
            },
            {
                "Component": "Reputation-based trust aggregation",
                "Status": "Pending",
            },
            {
                "Component": "Adversarial client experiments",
                "Status": "Pending",
            },
            {
                "Component": "Formal privacy mechanism",
                "Status": "Pending",
            },
        ]
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()
st.caption(
    "Academic project demonstration • Results are read from local JSON files."
)

