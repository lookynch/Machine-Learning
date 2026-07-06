# Übung 07 – Entscheidungsbaum (Klassifikation) | Datengenerierung
# ================================================
# Erzeugt wein.csv aus dem sklearn-Datensatz load_wine: 13 chemische Merkmale
# von Weinen und die Rebsorte (target: 0/1/2) als letzte Spalte.
# Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige CSV
# mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True)
feature_names = load_wine().feature_names

data = np.column_stack([X, y])
header = ",".join(feature_names) + ",target"

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header=header, comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen, {data.shape[1]} Spalten)")
