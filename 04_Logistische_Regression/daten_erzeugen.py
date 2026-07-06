# Übung 04 – Logistische Regression | Datengenerierung
# ================================================
# Erzeugt zwei_klassen.csv: zwei Merkmale x1, x2 und ein Klassenlabel (0/1).
# Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige CSV
# mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.2,
    random_state=42,
)

data = np.column_stack([X, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "zwei_klassen.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x1,x2,label",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
