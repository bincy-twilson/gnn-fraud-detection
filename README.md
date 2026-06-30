# GNN Fraud Detection

Detecting fraudulent Bitcoin transactions using Graph Neural Networks (GNNs).
Built during a 1-month AI/ML internship.

## Project overview

Traditional ML models look at each transaction in isolation.
This project models transactions as a **graph** — where edges between
nodes represent shared entities (cards, IPs, devices) — and trains
GNNs to detect fraud rings by learning from neighbourhood structure.

## Dataset

**Elliptic Bitcoin Dataset** — 203,769 Bitcoin transactions across 49 time steps.
- 4,545 confirmed fraud transactions (class 1)
- 42,019 confirmed legitimate transactions (class 2)
- 157,205 unlabelled transactions
- 234,355 edges between transactions

## Models trained

| Model      | AUC-ROC | Precision | Recall | F1 (fraud) |
|------------|---------|-----------|--------|------------|
| GCN        | 0.8721  | 0.45      | 0.52   | 0.48       |
| GraphSAGE  | 0.9106  | 0.82      | 0.52   | 0.64       |
| GAT        | 0.8838  | 0.31      | 0.62   | 0.41       |

**Winner: GraphSAGE** with AUC of 0.91 and precision of 0.82.

## Project structure
gnn-fraud-detection/
├── data/
│   ├── elliptic_txs_features.csv
│   ├── elliptic_txs_classes.csv
│   ├── elliptic_txs_edgelist.csv
│   ├── pyg_data.pt
│   ├── predictions.csv
│   └── gcn_results.png
├── src/
│   ├── explore_data.py
│   ├── build_graph.py
│   ├── prepare_pyg.py
│   ├── gcn_model.py
│   ├── graphsage_model.py
│   ├── gat_model.py
│   ├── predict.py
│   └── dashboard.py
└── README.md

## Setup

```bash
python -m venv gnn-fraud
gnn-fraud\Scripts\activate        # Windows
pip install torch torch-geometric
pip install networkx pandas matplotlib scikit-learn seaborn streamlit plotly
```

## Run the dashboard

```bash
streamlit run src/dashboard.py
```

## Key learnings

- GNNs outperform traditional ML by leveraging graph structure
- Class imbalance (2.2% fraud) requires weighted loss functions
- AUC-ROC and F1 are better metrics than accuracy for fraud
- GraphSAGE handles large sparse graphs better than GCN or GAT

## Tech stack

Python · PyTorch · PyTorch Geometric · NetworkX · Streamlit · Plotly