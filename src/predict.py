import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# ── Rebuild model architecture ───────────────────────────
class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(p=0.3)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv3(x, edge_index)
        return x

# ── Load data and model ──────────────────────────────────
data = torch.load("data/pyg_data.pt", weights_only=False)
model = GraphSAGE(in_channels=166, hidden_channels=64, out_channels=2)
model.load_state_dict(torch.load("data/graphsage_model.pt", weights_only=True))
model.eval()

# ── Run predictions on full graph ────────────────────────
with torch.no_grad():
    out  = model(data.x, data.edge_index)
    prob = F.softmax(out, dim=1)[:, 1]   # fraud probability 0–1
    pred = out.argmax(dim=1)             # 0=legit, 1=fraud

# ── Load original transaction IDs ───────────────────────
features = pd.read_csv("data/elliptic_txs_features.csv", header=None)
features.columns = ["txId"] + [f"f{i}" for i in range(1, 167)]
classes  = pd.read_csv("data/elliptic_txs_classes.csv")
df = features.merge(classes, on="txId")

# ── Build results dataframe ──────────────────────────────
results = pd.DataFrame({
    "txId"        : df["txId"].values,
    "true_label"  : df["class"].values,
    "predicted"   : ["Fraud" if p == 1 else "Legit" for p in pred.numpy()],
    "fraud_prob"  : prob.numpy().round(4)
})

# ── Show top 20 highest-risk transactions ────────────────
print("=== Top 20 Highest Risk Transactions ===")
top_fraud = results.sort_values("fraud_prob", ascending=False).head(20)
print(top_fraud.to_string(index=False))

# ── Show summary stats ───────────────────────────────────
print("\n=== Prediction Summary ===")
print(f"Total transactions  : {len(results):,}")
print(f"Flagged as fraud    : {(pred == 1).sum().item():,}")
print(f"Flagged as legit    : {(pred == 0).sum().item():,}")
print(f"\nHigh risk (prob > 0.8) : {(prob > 0.8).sum().item():,}")
print(f"Medium risk (0.5–0.8)  : {((prob > 0.5) & (prob <= 0.8)).sum().item():,}")
print(f"Low risk (prob < 0.5)  : {(prob < 0.5).sum().item():,}")

# ── Save results ─────────────────────────────────────────
results.to_csv("data/predictions.csv", index=False)
print("\nAll predictions saved to data/predictions.csv")