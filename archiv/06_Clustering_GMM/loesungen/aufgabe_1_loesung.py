# Übung 06 – GMM/EM | Aufgabe 1: LÖSUNG (E-Step)
# ===============================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "clusters.csv")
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

    # E-Step
    distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
    responsibilities = (mixing_weights / variances.T) * np.exp(-0.5 * (distances ** 2) / variances.T)
    responsibilities /= responsibilities.sum(axis=1, keepdims=True)
    predictions = np.argmax(responsibilities, axis=1)

    # M-Step
    r_sum = responsibilities.sum(axis=0)
    for k in range(n_clusters):
        if r_sum[k] > 0:
            centers[k] = (responsibilities[:, k, None] * X).sum(axis=0) / r_sum[k]
            variances[k] = max(
                (responsibilities[:, k] * np.linalg.norm(X - centers[k], axis=1) ** 2).sum() / (2 * r_sum[k]),
                1e-6,
            )
    mixing_weights = r_sum / len(X)

    converged = np.array_equal(predictions, predictions_old)

print(f"Iterationen: {it}")
print(f"Adjusted Rand Index: {adjusted_rand_score(labels, predictions):.3f}")
print(f"Silhouette Score:    {silhouette_score(X, predictions):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (title, lab) in zip(axes, [("Ground Truth", labels), ("Vorhersage (GMM)", predictions)]):
    for i in np.unique(lab):
        m = lab == i
        ax.scatter(X[m, 0], X[m, 1], s=15)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
plt.tight_layout()
plt.show()
