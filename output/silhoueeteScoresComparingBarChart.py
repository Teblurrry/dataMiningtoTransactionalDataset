import matplotlib.pyplot as plt
from scipy.stats import alpha

algorithms = ['K-Means', 'DBSCAN', 'GMM']
scores = [0.5905, 0.7331, 0.1822]

plt.figure(figsize=(8, 5))
bars = plt.bar(algorithms, scores, color=['skyblue', 'salmon', 'green'])

for bar, score in zip(bars, scores):
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{score:.4f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.title('Silhouette Scores of 3 Clustering Algorithms')
plt.ylabel('Silhouette Score')
plt.ylim(0, max(scores) + 0.1)
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()