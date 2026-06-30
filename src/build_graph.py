import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load data
features = pd.read_csv("data/elliptic_txs_features.csv", header=None)
classes  = pd.read_csv("data/elliptic_txs_classes.csv")
edges    = pd.read_csv("data/elliptic_txs_edgelist.csv")

# Rename columns for clarity
features.columns = ["txId"] + [f"f{i}" for i in range(1, 167)]
print("Features columns:", features.columns[:5].tolist(), "...")

# Merge labels onto features
df = features.merge(classes, on="txId")
print("\nMerged shape:", df.shape)
print("Label counts:\n", df["class"].value_counts())

# Build the graph using NetworkX
G = nx.from_pandas_edgelist(edges, source="txId1", target="txId2")
print("\n=== GRAPH STATS ===")
print(f"Nodes : {G.number_of_nodes():,}")
print(f"Edges : {G.number_of_edges():,}")
print(f"Is connected: {nx.is_connected(G)}")

# Visualise a small subgraph (first 50 nodes only)
sub_nodes = list(G.nodes())[:50]
sub_G = G.subgraph(sub_nodes)

plt.figure(figsize=(10, 7))
pos = nx.spring_layout(sub_G, seed=42)
nx.draw(sub_G, pos, node_size=80, node_color="steelblue",
        edge_color="gray", alpha=0.7, with_labels=False)
plt.title("Sample subgraph — first 50 transactions")
plt.tight_layout()
plt.savefig("data/sample_graph.png")
plt.show()
print("\nGraph image saved to data/sample_graph.png")