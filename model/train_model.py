"""
train_model.py
----------------
This script takes your notebook's logic and turns it into a reusable,
saveable model. Run this ONCE to produce two files:
    - scaler.pkl        (the StandardScaler, fitted on training data)
    - kmeans_model.pkl   (the trained KMeans clustering model)

These .pkl files are what your FastAPI app will load later to make
predictions on NEW customers, without retraining every time.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# 1. Load the data (same as your notebook)
df = pd.read_csv("Mall_Customers.csv")

# 2. Select the same two features you used for clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# 3. Scale the data (must use the SAME scaler later on new data)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train KMeans with k=5 (your chosen, validated cluster count)
kmeans = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
kmeans.fit(X_scaled)

# 5. Label each cluster with a human-readable name based on its
#    average income and spending score. This makes the API output
#    meaningful instead of just returning "Cluster 3".
df["Cluster"] = kmeans.labels_
cluster_summary = df.groupby("Cluster")[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].mean()

def label_level(value, low_cutoff, high_cutoff, low_name, mid_name, high_name):
    if value < low_cutoff:
        return low_name
    elif value > high_cutoff:
        return high_name
    return mid_name

income_vals = cluster_summary["Annual Income (k$)"]
spend_vals = cluster_summary["Spending Score (1-100)"]

# Use tertile-style cutoffs across the 5 cluster averages so the
# middle cluster gets its own "Average" label instead of colliding
# with a High/Low group.
income_low_cut, income_high_cut = income_vals.quantile([0.33, 0.66])
spend_low_cut, spend_high_cut = spend_vals.quantile([0.33, 0.66])

cluster_names = {}
for cluster_id, row in cluster_summary.iterrows():
    income_level = label_level(
        row["Annual Income (k$)"], income_low_cut, income_high_cut,
        "Low Income", "Average Income", "High Income",
    )
    spend_level = label_level(
        row["Spending Score (1-100)"], spend_low_cut, spend_high_cut,
        "Low Spender", "Average Spender", "High Spender",
    )
    cluster_names[int(cluster_id)] = f"{income_level}, {spend_level}"

print("Cluster summary (avg income / avg spending score):")
print(cluster_summary)
print("\nCluster name mapping:")
print(cluster_names)

# 6. Save everything the API will need
joblib.dump(scaler, "scaler.pkl")
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(cluster_names, "cluster_names.pkl")

print("\nSaved: scaler.pkl, kmeans_model.pkl, cluster_names.pkl")
