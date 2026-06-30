import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# ── Load data ────────────────────────────────────────────
data = torch.load("data/pyg_data.pt", weights_only=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── GraphSAGE model ──────────────────────────────────────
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

# ── Setup ────────────────────────────────────────────────
model = GraphSAGE(
    in_channels=data.x.shape[1],
    hidden_channels=64,
    out_channels=2
).to(device)

data = data.to(device)

# Increase fraud weight to 12x to boost recall
class_weights = torch.tensor([1.0, 12.0], dtype=torch.float).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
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

print("\nTraining GraphSAGE...")
losses = []
for epoch in range(1, 101):
    loss = train()
    losses.append(loss)
    if epoch % 10 == 0:
        _, _, _, auc = evaluate(data.test_mask)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Test AUC: {auc:.4f}")

# ── Results ──────────────────────────────────────────────
print("\n=== GraphSAGE Final Results ===")
y_true, y_pred, y_prob, auc = evaluate(data.test_mask)
print(f"AUC-ROC: {auc:.4f}")
print(classification_report(y_true, y_pred,
      target_names=["Legit", "Fraud"]))

# ── Compare with GCN ────────────────────────────────────
print("=== Model Comparison ===")
print(f"{'Model':<12} {'AUC':>6}")
print(f"{'GCN':<12} {'0.8721':>6}")
print(f"{'GraphSAGE':<12} {auc:>6.4f}")

torch.save(model.state_dict(), "data/graphsage_model.pt")
print("\nModel saved to data/graphsage_model.pt")