# Erzeugt den Datensatz data_regression.csv (deterministisch).
# ============================================================
# Wahre Funktion: y = 1.5 + 0.8*x - 0.5*x^2 + 0.3*x^3 + 1.0*cos(x) + Rauschen
# x im Bereich [-2, 2]. Spalten der CSV: index, x, y (mit Kopfzeile ",x,y").
#
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np

rng = np.random.default_rng(seed=7)
n = 400

x = np.sort(rng.uniform(-2.0, 2.0, size=n))   # sortiert -> schönere Plots
y = 1.5 + 0.8 * x - 0.5 * x**2 + 0.3 * x**3 + 1.0 * np.cos(x)
y = y + rng.normal(0.0, 0.15, size=n)          # additives Rauschen

rows = np.column_stack([np.arange(n), x, y])

out_path = os.path.join(os.path.dirname(__file__), "data_regression.csv")
header = ",x,y"
np.savetxt(out_path, rows, delimiter=",", header=header, comments="",
           fmt=["%d", "%.15g", "%.15g"])
print(f"{n} Zeilen geschrieben nach {out_path}")
