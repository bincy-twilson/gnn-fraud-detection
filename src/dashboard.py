import streamlit as st
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="GNN Fraud Detection", layout="wide")

# ── Load predictions ─────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("data/predictions.csv")

df = load_data()

# ── Sidebar filters ──────────────────────────────────────
st.sidebar.title("Filters")
risk_threshold = st.sidebar.slider(
    "Fraud probability threshold", 0.0, 1.0, 0.5, 0.05)
show_only = st.sidebar.selectbox(
    "Show transactions",
    ["All", "Flagged as Fraud", "Flagged as Legit", "Confirmed Fraud (label=1)"])

# ── Title ────────────────────────────────────────────────
st.title("GNN Fraud Detection Dashboard")
st.caption("GraphSAGE model trained on the Elliptic Bitcoin dataset")

# ── Top metrics ──────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total transactions",  f"{len(df):,}")
col2.metric("Flagged as fraud",    f"{(df['fraud_prob'] >= risk_threshold).sum():,}")
col3.metric("High risk (>0.8)",    f"{(df['fraud_prob'] > 0.8).sum():,}")
col4.metric("Confirmed fraud",
            f"{(df['true_label'] == '1').sum():,}")

st.divider()

# ── Two column layout ─────────────────────────────────────
left, right = st.columns(2)

# ── Fraud probability distribution ───────────────────────
with left:
    st.subheader("Fraud probability distribution")
    fig = px.histogram(df, x="fraud_prob", nbins=50,
                       color_discrete_sequence=["steelblue"])
    fig.add_vline(x=risk_threshold, line_dash="dash",
                  line_color="red",
                  annotation_text=f"Threshold {risk_threshold}")
    fig.update_layout(
        xaxis_title="Fraud probability",
        yaxis_title="Number of transactions",
        showlegend=False, height=350)
    st.plotly_chart(fig, use_container_width=True)

# ── Risk breakdown pie ───────────────────────────────────
with right:
    st.subheader("Risk level breakdown")
    high   = (df["fraud_prob"] > 0.8).sum()
    medium = ((df["fraud_prob"] > 0.5) & (df["fraud_prob"] <= 0.8)).sum()
    low    = (df["fraud_prob"] <= 0.5).sum()
    fig2 = go.Figure(go.Pie(
        labels=["High risk", "Medium risk", "Low risk"],
        values=[high, medium, low],
        marker_colors=["#E24B4A", "#EF9F27", "#1D9E75"],
        hole=0.4))
    fig2.update_layout(height=350)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Transaction table ────────────────────────────────────
st.subheader("Transaction details")

# Apply filters
filtered = df.copy()
if show_only == "Flagged as Fraud":
    filtered = filtered[filtered["predicted"] == "Fraud"]
elif show_only == "Flagged as Legit":
    filtered = filtered[filtered["predicted"] == "Legit"]
elif show_only == "Confirmed Fraud (label=1)":
    filtered = filtered[filtered["true_label"] == "1"]

filtered = filtered[filtered["fraud_prob"] >= risk_threshold]
filtered = filtered.sort_values("fraud_prob", ascending=False)

st.write(f"Showing {len(filtered):,} transactions")

# Colour code the fraud probability
st.dataframe(
    filtered.head(500).style.background_gradient(
        subset=["fraud_prob"], cmap="RdYlGn_r"),
    use_container_width=True,
    height=400)

st.divider()

# ── Model comparison ─────────────────────────────────────
st.subheader("Model comparison")
comparison = pd.DataFrame({
    "Model"     : ["GCN", "GraphSAGE", "GAT"],
    "AUC-ROC"   : [0.8721, 0.9106, 0.8838],
    "Precision" : [0.45, 0.82, 0.31],
    "Recall"    : [0.52, 0.52, 0.62],
    "F1 (fraud)": [0.48, 0.64, 0.41],
})
fig3 = px.bar(comparison.melt(id_vars="Model"),
              x="variable", y="value", color="Model",
              barmode="group",
              color_discrete_map={
                  "GCN": "#B4B2A9",
                  "GraphSAGE": "#1D9E75",
                  "GAT": "#7F77DD"})
fig3.update_layout(
    xaxis_title="Metric",
    yaxis_title="Score",
    yaxis_range=[0, 1],
    height=350)
st.plotly_chart(fig3, use_container_width=True)

st.caption("Project by Bincy | GNN Fraud Detection Internship")