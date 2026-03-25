import matplotlib
matplotlib.use('TkAgg')  # Fix for graph display

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

print("Starting program...")

# Load dataset
data = pd.read_csv('Mall_Customers.csv')
print("Dataset loaded successfully")

# Select relevant features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

print("Elbow method done")

# Plot elbow graph
plt.figure()
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

# Apply KMeans
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

print("Clustering done")

# Plot clusters
plt.figure()
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y_kmeans)
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments')
plt.show()

print("Program finished")