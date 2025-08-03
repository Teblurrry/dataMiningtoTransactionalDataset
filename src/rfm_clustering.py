import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import  StandardScaler
from sklearn.cluster import  KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import  silhouette_score

#DATA CLEANING:

#dataset loading
df = pd.read_csv("/Users/cynthia/PycharmProjects/dataMiningProject/data/online_retail_II.csv", encoding='ISO-8859-1')
#dropping missing customer ID
df.dropna(subset=["Customer ID"], inplace=True)
#removing returns, aka negative quantities
df = df[df["Quantity"] > 0]
#calculating totalPrice
df["TotalPrice"] = df["Quantity"] * df["Price"]
#converting InvoiceDate to dateTime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

#RFM FEATURES CREATING

#1 day after last transaction
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
#grouping by customer ID to compute RFM
rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days, #recency
    "Invoice": "nunique", #frequency, //number of unique invoices
    "TotalPrice": "sum" #monetary
}).reset_index()

rfm.columns = ["CustomerID", "Recency", "Frequency", "Monetary"]

#STANDARDIZE RFM FEATURES
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

#KMEANS CLUSTERING

#different k-values trying
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans_labels = kmeans.fit_predict(rfm_scaled)

rfm["KMeans_Cluster"] = kmeans_labels
kmeans_score = silhouette_score(rfm_scaled, kmeans_labels)
print(f"K-Means Silhouette Score: {kmeans_score:.4f}")

#DBSCAN CLUSTERING
dbscan = DBSCAN(eps=0.7, min_samples=5)
dbscan_labels = dbscan.fit_predict(rfm_scaled)

rfm["DBSCAN_Cluster"] = dbscan_labels
#dbscan_score = silhouette_score(rfm_scaled, dbscan_labels) if len(set(dbscan_labels)) > 1 else -1
#filter out noise points (-1)
mask = dbscan_labels != -1
#check if there're at least 2 clusters(noise excluding)
if len(set(dbscan_labels[mask])) > 1:
    dbscan_score = silhouette_score(rfm_scaled[mask], dbscan_labels[mask])
else:
    dbscan_score = -1
print(f"DBSCAN Silouette Score: {dbscan_score:.4f}")

#GMM
gmm = GaussianMixture(n_components=4, random_state=42)
gmm_labels = gmm.fit_predict(rfm_scaled)

rfm["GMM_Cluster"] = gmm_labels
gmm_score = silhouette_score(rfm_scaled, gmm_labels)
print(f"GMM Silhouette Score: {gmm_score:.4f}")

#CLUSTER COUNTS SHOWING
print("K-Means Cluster Counts:\n", rfm["KMeans_Cluster"].value_counts())
print("DBSCAN Cluster Counts: \n", rfm["DBSCAN_Cluster"].value_counts())
print("GMM Cluster Counts:\n", rfm["GMM_Cluster"].value_counts())