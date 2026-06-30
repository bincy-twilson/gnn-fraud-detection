import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# ── Load data ────────────────────────────────────────────
data = torch.load("data/pyg_data.pt", weights_only=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── GAT model ────────────────────────────────────────────
class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super().__init__()
        # heads=4 means 4 attention heads running in parallel
        self.conv1 = GATConv(in_channels, hidden_channels,
                             heads=heads, dropout=0.3)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels,
                             heads=heads, dropout=0.3)
        # Final layer: concat=False averages the heads
        self.conv3 = GATConv(hidden_channels * heads, out_channels,
                             heads=1, concat=False, dropout=0.3)
        self.dropout = torch.nn.Dropout(p=0.3)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)               # ELU works better than ReLU for GAT
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.conv3(x, edge_index)
        return x

# ── Setup ────────────────────────────────────────────────
model = GAT(
    in_channels=data.x.shape[1],
    hidden_channels=32,            # smaller because heads multiply it
    out_channels=2,
    heads=4
).to(device)

data = data.to(device)

# Higher fraud weight to push recall up
class_weights = torch.tensor([1.0, 15.0], dtype=torch.float).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# ── Train ────────────────────────────────────────────────
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate(mask):
    model.eval()
    with torch.no_grad():
        out  = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        prob = F.softmax(out, dim=1)[:, 1]
        y_true = data.y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()
        y_prob = prob[mask].cpu().numpy()
        auc = roc_auc_score(y_true, y_prob)
        return y_true, y_pred, y_prob, auc

print("\nTraining GAT...")
print("(GAT is slower than GCN/GraphSAGE due to attention heads — be patient!)\n")
losses = []
for epoch in range(1, 101):
    loss = train()
    losses.append(loss)
    if epoch % 10 == 0:
        _, _, _, auc = evaluate(data.test_mask)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Test AUC: {auc:.4f}")

# ── Final results ────────────────────────────────────────
print("\n=== GAT Final Results ===")
y_true, y_pred, y_prob, auc = evaluate(data.test_mask)
print(f"AUC-ROC: {auc:.4f}")
print(classification_report(y_true, y_pred,
      target_names=["Legit", "Fraud"]))

# ── Full 3-model comparison ───────────────────────────────
print("=== Final Model Comparison ===")
print(f"{'Model':<12} {'AUC':>7}  {'Note'}")
print(f"{'GCN':<12} {'0.8721':>7}  Baseline")
print(f"{'GraphSAGE':<12} {'0.9106':>7}  Better aggregation")
print(f"{'GAT':<12} {auc:>7.4f}  Attention on neighbours")

torch.save(model.state_dict(), "data/gat_model.pt")
print("\nModel saved to data/gat_model.pt")