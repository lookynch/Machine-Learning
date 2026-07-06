# Übung 02 – Polynomiale Regression | Datengenerierung
# ================================================
# Erzeugt sinus_daten.csv: x -> y mit einem kubischen Zusammenhang plus
# Rauschen. Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige
# CSV mit np.genfromtxt ein.
import os
import numpy as np

rng = np.random.default_rng(42)
n = 150
x = rng.uniform(-3, 3, size=n)
y = 0.5 * x**3 - x**2 + 2 + rng.normal(0, 2, size=n)

data = np.column_stack([x, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus_daten.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x,y",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
