# Übung 10 – Support Vector Machine (SVM) | Datengenerierung
# ================================================
# Erzeugt monde.csv: zwei ineinander verschränkte Halbmonde (make_moons).
# Die Klassen sind NICHT linear trennbar - ideal, um lineare gegen
# RBF-Kernel-SVMs zu vergleichen. Nur zur Reproduktion der CSV;
# Aufgabe/Lösung lesen die fertige CSV mit np.genfromtxt ein.
import os
import numpy as np
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=300, noise=0.3, random_state=42)

data = np.column_stack([X, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "monde.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x1,x2,label",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
