# Übung 11 – Support Vector Regression (SVR) | Datengenerierung
# ================================================
# Erzeugt sinus.csv: verrauschte Sinuskurve y = sin(x) + Rauschen.
# Nichtlinearer Zusammenhang - ideal für eine SVR mit RBF-Kernel.
# Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige
# CSV mit np.genfromtxt ein.
import os
import numpy as np

rng = np.random.default_rng(42)
x = np.sort(rng.uniform(0, 6, 120))          # Merkmal
y = np.sin(x) + rng.normal(0, 0.15, 120)     # verrauschtes Ziel

data = np.column_stack([x, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x,y",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
