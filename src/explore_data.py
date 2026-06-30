import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load all 3 files
features = pd.read_csv("data/elliptic_txs_features.csv", header=None)
classes  = pd.read_csv("data/elliptic_txs_classes.csv")
edges    = pd.read_csv("data/elliptic_txs_edgelist.csv")

# === FEATURES ===
print("=== FEATURES ===")
print(f"Shape: {features.shape}")
print(features.head(3))

# === CLASSES ===
print("\n=== CLASSES (Labels) ===")
print(f"Shape: {classes.shape}")
print(classes['class'].value_counts())

# === EDGES ===
print("\n=== EDGES ===")
print(f"Shape: {edges.shape}")
print(edges.head(3))

# === CLASS IMBALANCE PLOT ===
label_counts = classes[classes['class'] != 'unknown']['class'].value_counts()
plt.figure(figsize=(6, 4))
sns.barplot(x=label_counts.index, y=label_counts.values, palette=["tomato", "steelblue"])
plt.title("Fraud vs Legit Transactions")
plt.xlabel("Class (1 = Fraud, 2 = Legit)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("data/class_distribution.png")
plt.show()
print("\nPlot saved to data/class_distribution.png")