from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from src.rfm_clustering import rfm_scaled, rfm

rfm['Cluster'] = rfm['DBSCAN_Cluster']

#dimensionality reduction
pca = PCA(n_components=2)
pca_result = pca.fit_transform(rfm_scaled)

#plotting
plt.figure(figsize=(8,6))
scatter = plt.scatter(pca_result[:,0], pca_result[:,1],
                      c=rfm['Cluster'], cmap='rainbow', alpha=0.6)
plt.title("2D PCA Projection of Customer Clusters with DBSCAN")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.colorbar(scatter, label="Cluster")
plt.show()