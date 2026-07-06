# Erzeugt iris.csv aus dem sklearn-Iris-Datensatz.
# ================================================
# Spalten: 4 Merkmale + target (letzte Spalte), mit Kopfzeile.
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
data = np.column_stack([iris.data, iris.target])
header = ",".join(list(iris.feature_names) + ["target"])

out = os.path.join(os.path.dirname(__file__), "iris.csv")
np.savetxt(out, data, delimiter=",", header=header, comments="", fmt="%.6g")
print(f"{data.shape[0]} Zeilen, {data.shape[1]} Spalten -> {out}")
