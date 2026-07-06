# Übung 13 – Gaussian Mixture | Datengenerierung
# ================================================
# Erzeugt cluster_daten.csv: 3 Cluster mit UNTERSCHIEDLICHER Form/Kovarianz
# (auch schräg/anisotrop). Dadurch beschreibt ein GMM die Daten besser als
# K-Means, das nur kugelförmige Cluster gut findet. Nur zur Reproduktion der
# CSV; Aufgabe/Lösung lesen die fertige CSV mit np.genfromtxt ein.
import os
import numpy as np

rng = np.random.default_rng(42)

# Drei Cluster mit verschiedenen Mittelpunkten und Kovarianzmatrizen
mean0 = [0.0, 0.0]
cov0 = [[1.0, 0.8], [0.8, 1.0]]        # schräg (positiv korreliert)

mean1 = [6.0, 6.0]
cov1 = [[2.5, -1.8], [-1.8, 2.5]]      # schräg (negativ korreliert), breiter

mean2 = [0.0, 7.0]
cov2 = [[0.4, 0.0], [0.0, 3.0]]        # anisotrop, in y-Richtung gestreckt

X0 = rng.multivariate_normal(mean0, cov0, size=150)
X1 = rng.multivariate_normal(mean1, cov1, size=150)
X2 = rng.multivariate_normal(mean2, cov2, size=150)

X = np.vstack([X0, X1, X2])
y = np.repeat([0, 1, 2], 150)

data = np.column_stack([X, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "cluster_daten.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x1,x2,label",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
