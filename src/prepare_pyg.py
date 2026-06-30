import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
import numpy as np

# ── Load files ──────────────────────────────────────────
features = pd.read_csv("data/elliptic_txs_features.csv", header=None)
classes  = pd.read_csv("data/elliptic_txs_classes.csv")
edges    = pd.read_csv("data/elliptic_txs_edgelist.csv")

# ── Rename columns ───────────────────────────────────────
features.columns = ["txId"] + [f"f{i}" for i in range(1, 167)]

# ── Merge labels ─────────────────────────────────────────
df = features.merge(classes, on="txId")

# ── Map transaction IDs to integer indices ────────────────
# GNNs need nodes numbered 0, 1, 2, ... not raw IDs
node_ids = {txid: idx for idx, txid in enumerate(df["txId"])}

# ── Node features (columns f1 to f166) ──────────────────
feature_cols = [f"f{i}" for i in range(1, 167)]
X = df[feature_cols].values.astype(np.float32)

# Normalise features (zero mean, unit variance)
scaler = StandardScaler()
X = scaler.fit_transform(X)
x = torch.tensor(X, dtype=torch.float)

# ── Labels: 1=fraud → 1, 2=legit → 0, unknown → -1 ──────
label_map = {"1": 1, "2": 0, "unknown": -1}
y_raw = df["class"].astype(str).map(label_map).values
y = torch.tensor(y_raw, dtype=torch.long)

# ── Build edge index ─────────────────────────────────────
# Only keep edges where BOTH nodes exist in our node map
src, dst = [], []
for _, row in edges.iterrows():
    if row["txId1"] in node_ids and row["txId2"] in node_ids:
        src.append(node_ids[row["txId1"]])
        dst.append(node_ids[row["txId2"]])

edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)

# ── Create PyG Data object ───────────────────────────────
data = Data(x=x, edge_index=edge_index, y=y)

# ── Train/test mask (only labelled nodes) ────────────────
labelled = y != -1
labelled_idx = labelled.nonzero(as_tuple=True)[0]

# 80% train, 20% test
split = int(0.8 * len(labelled_idx))
train_idx = labelled_idx[:split]
test_idx  = labelled_idx[split:]

data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
data.test_mask  = torch.zeros(data.num_nodes, dtype=torch.bool)
data.train_mask[train_idx] = True
data.test_mask[test_idx]   = True

# ── Summary ──────────────────────────────────────────────
print("=== PyG Data Object ===")
print(data)
print(f"\nNode features shape : {data.x.shape}")
print(f"Labels shape        : {data.y.shape}")
print(f"Edge index shape    : {data.edge_index.shape}")
print(f"\nTrain nodes : {data.train_mask.sum().item():,}")
print(f"Test nodes  : {data.test_mask.sum().item():,}")
print(f"Fraud nodes : {(data.y == 1).sum().item():,}")
print(f"Legit nodes : {(data.y == 0).sum().item():,}")

# ── Save for use in model training ───────────────────────
torch.save(data, "data/pyg_data.pt")
print("\nSaved to data/pyg_data.pt — ready for GNN training!")