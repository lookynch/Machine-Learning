# Übung 06 – GMM/EM | Aufgabe 2: Lücken füllen (M-Step)
# =====================================================
# Der E-Step ist vorgegeben. Ersetze jedes ? im M-Step durch eine sinnvolle Größe.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Daten aus CSV laden (Spalten: feature1, feature2, label)
CSV_PATH = os.path.join(os.path.dirname(__file__), "clusters.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]
labels = data[:, 2].astype(int)
n_clusters = len(np.unique(labels))

rng = np.random.default_rng(0)
centers = rng.uniform(0, 10, size=(n_clusters, 2))
variances = np.ones((n_clusters, 1))
mixing_weights = np.ones(n_clusters) / n_clusters
predictions = np.zeros(len(X), dtype=int)

converged = False
it = 0
while not converged and it < 100:
    it += 1
    predictions_old = predictions.copy()

    # E-Step (vorgegeben)
    # ===================
    distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    responsibilities = (mixing_weights / variances.T) * np.exp(-0.5 * (distances ** 2) / variances.T)
    responsibilities /= responsibilities.sum(axis=1, keepdims=True)
    predictions = np.argmax(responsibilities, axis=1)

    # M-Step: Center, Varianzen und Mischungsgewichte neu berechnen
    # =============================================================
    r_sum = responsibilities.sum(axis=0)   # Summe der responsibilities je Cluster
    for k in range(n_clusters):
        if r_sum[k] > 0:
            # gewichteter Mittelwert der Punkte -> neues Zentrum
            centers[k] = (responsibilities[:, k, None] * X).sum(axis=0) / ?     # ? -> Normierung je Cluster
            # gewichtete mittlere quadr. Distanz -> neue Varianz
            variances[k] = max(
                (responsibilities[:, k] * np.linalg.norm(X - centers[k], axis=1) ** 2).sum() / (2 * ?),   # ? -> Normierung je Cluster
                1e-6,
            )
    mixing_weights = r_sum / ?    # ? -> Anzahl aller Datenpunkte

    converged = np.array_equal(predictions, predictions_old)

print(f"Adjusted Rand Index: {adjusted_rand_score(labels, predictions):.3f}")
print(f"Silhouette Score:    {silhouette_score(X, predictions):.3f}")

colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
plt.figure(figsize=(7, 6))
for i in range(n_clusters):
    m = predictions == i
    plt.scatter(X[m, 0], X[m, 1], s=15, color=colors[i], label=f"Cluster {i}")
plt.title("GMM – vorhergesagte Cluster")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.tight_layout()
plt.show()
