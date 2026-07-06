# Übung 13 – Gaussian Mixture | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "cluster_daten.csv")

# Aufgabe a) Daten einlesen. X aus den ersten beiden Spalten, y_true aus der
#            letzten Spalte (als int).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]
y_true = data[:, -1].astype(int)

# Aufgabe b) GaussianMixture(n_components=3, random_state=0) fitten und mit
#            predict(X) die Cluster zuweisen.
# --- LÖSUNG ---
gmm = GaussianMixture(n_components=3, random_state=0)
gmm.fit(X)
labels = gmm.predict(X)

# Aufgabe c) Clustergüte ausgeben: adjusted_rand_score (mit wahren Labels) und
#            silhouette_score (ohne wahre Labels).
# --- LÖSUNG ---
ari_gmm = adjusted_rand_score(y_true, labels)
sil_gmm = silhouette_score(X, labels)
print(f"GMM  Adjusted-Rand-Score: {ari_gmm:.3f}")
print(f"GMM  Silhouettenwert:     {sil_gmm:.3f}")

# Aufgabe d) Streudiagramm der Punkte, eingefärbt nach den GMM-Labels.
# --- LÖSUNG ---
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", alpha=0.7)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title(f"Gaussian Mixture (ARI = {ari_gmm:.3f})")

plt.tight_layout()

# Aufgabe e) Zum Vergleich KMeans(n_clusters=3, n_init=10, random_state=0)
#            fitten, dessen adjusted_rand_score ausgeben und vergleichen.
# --- LÖSUNG ---
km = KMeans(n_clusters=3, n_init=10, random_state=0)
labels_km = km.fit_predict(X)
ari_km = adjusted_rand_score(y_true, labels_km)
print(f"\nKMeans Adjusted-Rand-Score: {ari_km:.3f}")
if ari_gmm > ari_km:
    print("Fazit: GMM passt sich den schrägen/anisotropen Clustern besser an "
          "als K-Means (höherer ARI).")
else:
    print("Fazit: Hier liegen GMM und K-Means dicht beieinander.")

plt.show()
