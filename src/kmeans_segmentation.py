"""
Customer Segmentation using K-Means Clustering
Prodigy Infotech Machine Learning Internship - Task 02
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --------------------------------
# Load Dataset
# --------------------------------

data = pd.read_csv("../data/Mall_Customers.csv")

print("\nDataset Preview")
print(data.head())


# --------------------------------
# Feature Selection
# --------------------------------

features = data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]


# --------------------------------
# Elbow Method
# --------------------------------

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(features)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,6))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method for Optimal Number of Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("../outputs/elbow_method.png")
plt.show()


# --------------------------------
# K-Means Clustering
# --------------------------------

kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(features)

data["Cluster"] = clusters


# --------------------------------
# Model Evaluation
# --------------------------------

score = silhouette_score(features, clusters)
print("\nSilhouette Score:", score)


# --------------------------------
# Customer Segment Labels
# --------------------------------

cluster_names = {
    0: "Average Customers",
    1: "High Income High Spending",
    2: "Careful Customers",
    3: "Low Income Low Spending",
    4: "High Income Low Spending"
}

data["Customer Type"] = data["Cluster"].map(cluster_names)

print("\nCustomer Segments")
print(data[["CustomerID", "Customer Type"]].head())


# --------------------------------
# Cluster Statistics
# --------------------------------

print("\nCluster Summary")
print(
    data.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
    .mean()
)


# --------------------------------
# Visualization
# --------------------------------

plt.figure(figsize=(8,6))

sns.scatterplot(
    x=data["Annual Income (k$)"],
    y=data["Spending Score (1-100)"],
    hue=data["Cluster"],
    palette="Set1"
)

centers = kmeans.cluster_centers_

plt.scatter(
    centers[:,1],
    centers[:,2],
    s=200,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means Clustering")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()

plt.savefig("../outputs/customer_clusters.png")

plt.show()


# --------------------------------
# 3D Visualization of Clusters
# --------------------------------

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10,7))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    data["Age"],
    data["Annual Income (k$)"],
    data["Spending Score (1-100)"],
    c=data["Cluster"],
    cmap="Set1",
    s=50
)

ax.set_title("3D Customer Segmentation")
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score (1-100)")

plt.savefig("../outputs/customer_clusters_3D.png")

plt.show()