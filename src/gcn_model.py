import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sklearn.metrics import (classification_report,
                             roc_auc_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ── 1. Load prepared data ────────────────────────────────
data = torch.load("data/pyg_data.pt", weights_only=False)
print("Data loaded:", data)

# ── 2. Define GCN model ──────────────────────────────────
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(p=0.3)

    def forward(self, x, edge_index):
        # Layer 1: aggregate neighbour info
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        # Layer 2: deeper aggregation
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        # Layer 3: output layer
        x = self.conv3(x, edge_index)
        return x

# ── 3. Setup ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

model = GCN(
    in_channels=data.x.shape[1],   # 166 input features
    hidden_channels=64,             # 64 hidden units
    out_channels=2                  # 2 classes: fraud or legit
).to(device)

data = data.to(device)

# Class weights to handle imbalance (fraud is rare)
# ~42019 legit vs ~4545 fraud → weight fraud ~9x higher
class_weights = torch.tensor([1.0, 9.0], dtype=torch.float).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

# ── 4. Training loop ─────────────────────────────────────
def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    # Only compute loss on labelled training nodes
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

# ── 5. Evaluation ────────────────────────────────────────
def evaluate(mask):
    model.eval()
    with torch.no_grad():
        out  = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        prob = F.softmax(out, dim=1)[:, 1]  # fraud probability

        y_true = data.y[mask].cpu().numpy()
        y_pred = pred[mask].cpu().numpy()
        y_prob = prob[mask].cpu().numpy()

        auc = roc_auc_score(y_true, y_prob)
        return y_true, y_pred, y_prob, auc

# ── 6. Train for 100 epochs ──────────────────────────────
print("\nTraining GCN...")
losses = []
for epoch in range(1, 101):
    loss = train()
    losses.append(loss)
    if epoch % 10 == 0:
        _, _, _, auc = evaluate(data.test_mask)
        print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Test AUC: {auc:.4f}")

# ── 7. Final evaluation ──────────────────────────────────
print("\n=== Final Results on Test Set ===")
y_true, y_pred, y_prob, auc = evaluate(data.test_mask)
print(f"AUC-ROC Score: {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred,
      target_names=["Legit", "Fraud"]))

# ── 8. Plot training loss ────────────────────────────────
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(losses, color="steelblue")
plt.title("Training Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")

# ── 9. Confusion matrix ──────────────────────────────────
plt.subplot(1, 2, 2)
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"])
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")

plt.tight_layout()
plt.savefig("data/gcn_results.png")
plt.show()
print("\nResults saved to data/gcn_results.png")

# ── 10. Save model ───────────────────────────────────────
torch.save(model.state_dict(), "data/gcn_model.pt")
print("Model saved to data/gcn_model.pt")