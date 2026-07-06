# Übung 08 – Entscheidungsbaum (Regression) | Datengenerierung
# ================================================
# Erzeugt diabetes.csv aus dem sklearn-Datensatz load_diabetes: 10 (bereits
# skalierte) Merkmale und ein Maß für den Krankheitsverlauf (target) als
# letzte Spalte. Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die
# fertige CSV mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
feature_names = load_diabetes().feature_names

data = np.column_stack([X, y])
header = ",".join(feature_names) + ",target"

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header=header, comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen, {data.shape[1]} Spalten)")
