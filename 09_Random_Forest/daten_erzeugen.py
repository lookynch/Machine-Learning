# Übung 09 – Random Forest | Datengenerierung
# ================================================
# Erzeugt brustkrebs.csv aus dem sklearn-Datensatz load_breast_cancer: 30
# Merkmale aus Zellkern-Messungen und die Diagnose (target: 0 = bösartig,
# 1 = gutartig) als letzte Spalte. Die Feature-Namen enthalten Leerzeichen.
# Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige CSV
# mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names

data = np.column_stack([X, y])
header = ",".join(feature_names) + ",target"

CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header=header, comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen, {data.shape[1]} Spalten)")
