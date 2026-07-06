# Erzeugt roc_data.csv aus dem sklearn-Breast-Cancer-Datensatz.
# =============================================================
# Binäre Klassifikation (2 Klassen) – ideal für eine ROC-Kurve.
# Spalten: 30 Merkmale + target (letzte Spalte), mit Kopfzeile.
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np
from sklearn.datasets import load_breast_cancer

bc = load_breast_cancer()
data = np.column_stack([bc.data, bc.target])
header = ",".join(list(bc.feature_names) + ["target"])

out = os.path.join(os.path.dirname(__file__), "roc_data.csv")
np.savetxt(out, data, delimiter=",", header=header, comments="", fmt="%.6g")
print(f"{data.shape[0]} Zeilen, {data.shape[1]} Spalten -> {out}")
