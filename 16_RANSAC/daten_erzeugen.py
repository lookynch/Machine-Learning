# Übung 16 – RANSAC | Datengenerierung
# ================================================
# Erzeugt ausreisser.csv: linearer Zusammenhang x -> y (Steigung 1.1) mit
# etwas Rauschen und rund 18 kräftigen Ausreißern. Nur zur Reproduktion der
# CSV; Aufgabe/Lösung lesen die fertige CSV mit np.genfromtxt ein.
import os
import numpy as np

rng = np.random.default_rng(42)
n = 120
x = rng.uniform(0, 10, size=n)
y = 1.1 * x + 2 + rng.normal(0, 0.5, size=n)

# rund 18 Ausreißer erzeugen: zufällige Punkte stark nach oben verschieben
n_ausreisser = 18
idx = rng.choice(n, size=n_ausreisser, replace=False)
y[idx] += rng.uniform(8, 20, size=n_ausreisser)

data = np.column_stack([x, y])
CSV_PATH = os.path.join(os.path.dirname(__file__), "ausreisser.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="x,y",
           comments="", fmt="%.4f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen, {n_ausreisser} Ausreißer)")
