# Übung 06 – ROC und AUC | Datengenerierung
# ================================================
# Erzeugt brustkrebs.csv aus dem sklearn-Brustkrebsdatensatz: 30 Merkmale und
# das Ziel target (0 = bösartig, 1 = gutartig, letzte Spalte). Nur zur
# Reproduktion der CSV; Aufgabe/Lösung lesen die fertige CSV mit np.genfromtxt
# ein. Hinweis: manche Feature-Namen enthalten Leerzeichen – das ist als Header
# ok, beim Einlesen mit skip_header=1 wird die Kopfzeile übersprungen.
import os
import numpy as np
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names

data = np.column_stack([X, y])
header = ",".join(feature_names) + ",target"
CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header=header,
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen, {data.shape[1]} Spalten)")
