# Übung 12 – K-Means Clustering | Datengenerierung
# ================================================
# Erzeugt blobs.csv: 400 Punkte in 2D, verteilt auf 4 gut trennbare Cluster.
# Das wahre Cluster-Label wird nur zum späteren Vergleich mitgespeichert;
# K-Means selbst nutzt es NICHT zum Fitten. Nur zur Reproduktion der CSV;
# Aufgabe/Lösung lesen die fertige CSV mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=400, centers=4, cluster_std=0.9, random_state=42)

data = np.column_stack([X, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "blobs.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x1,x2,label",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
