# Übung 06 – GMM/EM | Aufgabe 3: Experiment
# =========================================
# Wie gut ist das Clustering für verschiedene Cluster-Anzahlen n?
# ARI wird berechnet; ergänze den Silhouette-Score (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Daten aus CSV laden (Spalten: feature1, feature2, label)
CSV_PATH = os.path.join(os.path.dirname(__file__), "clusters.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]
labels = data[:, 2].astype(int)
n_true = len(np.unique(labels))


def fit_gmm(X, n_clusters, rng):
    centers = rng.uniform(0, 10, size=(n_clusters, 2))
    variances = np.ones((n_clusters, 1))
    mixing_weights = np.ones(n_clusters) / n_clusters
    predictions = np.zeros(len(X), dtype=int)
    converged = False
    it = 0
    while not converged and it < 100:
        it += 1
        predictions_old = predictions.copy()
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        responsibilities = (mixing_weights / variances.T) * np.exp(-0.5 * (distances ** 2) / variances.T)
        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
        predictions = np.argmax(responsibilities, axis=1)
        r_sum = responsibilities.sum(axis=0)
        for k in range(n_clusters):
            if r_sum[k] > 0:
                centers[k] = (responsibilities[:, k, None] * X).sum(axis=0) / r_sum[k]
                variances[k] = max((responsibilities[:, k] * np.linalg.norm(X - centers[k], axis=1) ** 2).sum() / (2 * r_sum[k]), 1e-6)
        mixing_weights = r_sum / len(X)
        converged = np.array_equal(predictions, predictions_old)
    return predictions


n_values = list(range(2, 15 + 1))
silhouettes = []
aris = []
for n in n_values:
    predictions = fit_gmm(X, n, np.random.default_rng(seed=0))
    aris.append(adjusted_rand_score(labels, predictions))
    # TODO: Silhouette-Score berechnen und an silhouettes anhängen.
    #       Achtung: silhouette_score braucht mindestens 2 verschiedene Cluster
    #       -> sonst float('nan') anhängen.

plt.figure()
plt.plot(n_values, silhouettes, "o-r", label="Silhouette")
plt.plot(n_values, aris, "s-.b", label="ARI")
plt.axvline(n_true, color="gray", linestyle=":", label="wahre Anzahl")
plt.xlabel("Anzahl Cluster n")
plt.ylabel("Score")
plt.title("GMM – Modellgüte über die Cluster-Anzahl")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
