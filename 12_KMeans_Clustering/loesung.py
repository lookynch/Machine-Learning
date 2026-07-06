# Übung 12 – K-Means Clustering | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "blobs.csv")

# Aufgabe a) Daten einlesen. X aus den ersten beiden Spalten bilden. Die wahren
#            Labels werden fürs Clustering NICHT verwendet.
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]                 # nur die beiden Merkmale, ohne wahres Label

# Aufgabe b) Für k = 2..8 KMeans(n_clusters=k, n_init=10, random_state=0) fitten
#            und inertia_ sowie silhouette_score(X, labels) sammeln.
# --- LÖSUNG ---
k_werte = range(2, 9)
inertien = []
silhouetten = []
for k in k_werte:
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = km.fit_predict(X)
    inertien.append(km.inertia_)
    silhouetten.append(silhouette_score(X, labels))
    print(f"k={k}: inertia={km.inertia_:8.1f}  silhouette={silhouetten[-1]:.3f}")

# Aufgabe c) Zwei Plots: Ellbogenkurve (inertia_ über k) und Silhouettenwert über k.
# --- LÖSUNG ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(list(k_werte), inertien, marker="o")
ax1.set_xlabel("Anzahl Cluster k")
ax1.set_ylabel("Trägheit (inertia_)")
ax1.set_title("Ellbogenkurve")

ax2.plot(list(k_werte), silhouetten, marker="o", color="green")
ax2.set_xlabel("Anzahl Cluster k")
ax2.set_ylabel("Silhouettenwert")
ax2.set_title("Silhouettenwert über k")

plt.tight_layout()

# Aufgabe d) Bestes k anhand des höchsten Silhouettenwerts (np.argmax) bestimmen
#            und ausgeben; damit erneut fitten.
# --- LÖSUNG ---
bestes_k = list(k_werte)[int(np.argmax(silhouetten))]
print(f"\nBestes k (höchster Silhouettenwert): {bestes_k}")
km_best = KMeans(n_clusters=bestes_k, n_init=10, random_state=0)
labels_best = km_best.fit_predict(X)

# Aufgabe e) Streudiagramm der Punkte, eingefärbt nach den K-Means-Labels,
#            plus die Cluster-Zentren (cluster_centers_) als rotes X.
# --- LÖSUNG ---
fig2, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X[:, 0], X[:, 1], c=labels_best, cmap="viridis", alpha=0.7)
zentren = km_best.cluster_centers_
ax.scatter(zentren[:, 0], zentren[:, 1], marker="X", s=200,
           c="red", edgecolors="black", label="Cluster-Zentren")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title(f"K-Means Clustering (k = {bestes_k})")
ax.legend()

plt.tight_layout()
plt.show()
