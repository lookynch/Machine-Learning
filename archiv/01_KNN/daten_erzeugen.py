# Erzeugt wine.csv aus dem sklearn-Wine-Datensatz.
# =================================================
# Spalten: 13 Merkmale + target (letzte Spalte), mit Kopfzeile.
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np
from sklearn.datasets import load_wine

wine = load_wine()
data = np.column_stack([wine.data, wine.target])
header = ",".join(list(wine.feature_names) + ["target"])

out = os.path.join(os.path.dirname(__file__), "wine.csv")
np.savetxt(out, data, delimiter=",", header=header, comments="", fmt="%.6g")
print(f"{data.shape[0]} Zeilen, {data.shape[1]} Spalten -> {out}")
