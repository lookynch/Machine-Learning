# Erzeugt clusters.csv: 4 echte Cluster in 2D (deterministisch).
# ==============================================================
# Spalten: feature1, feature2, label (Ground-Truth-Cluster), mit Kopfzeile.
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np

rng = np.random.default_rng(seed=11)
n_clusters = 4
n_points = 120
spread = 0.7

true_centers = rng.uniform(0, 10, size=(n_clusters, 2))
X = np.vstack([rng.normal(c, spread, size=(n_points, 2)) for c in true_centers])
labels = np.repeat(np.arange(n_clusters), n_points)

data = np.column_stack([X, labels])
out = os.path.join(os.path.dirname(__file__), "clusters.csv")
np.savetxt(out, data, delimiter=",", header="feature1,feature2,label", comments="",
           fmt=["%.6g", "%.6g", "%d"])
print(f"{data.shape[0]} Zeilen -> {out}")
