# Übung 01 – Lineare Regression | Datengenerierung
# ================================================
# Erzeugt miete.csv: Wohnfläche (m^2) -> Kaltmiete (Euro), linearer Zusammenhang
# plus Rauschen. Nur zur Reproduktion der CSV; Aufgabe/Lösung lesen die fertige
# CSV mit np.genfromtxt ein.
import os
import numpy as np

rng = np.random.default_rng(42)
n = 120
wohnflaeche = rng.uniform(20, 120, size=n)                       # m^2
miete = 8.5 * wohnflaeche + 120 + rng.normal(0, 45, size=n)      # Euro

data = np.column_stack([wohnflaeche, miete])
CSV_PATH = os.path.join(os.path.dirname(__file__), "miete.csv")
np.savetxt(CSV_PATH, data, delimiter=",", header="wohnflaeche,miete",
           comments="", fmt="%.3f")
print(f"geschrieben: {CSV_PATH}  ({data.shape[0]} Zeilen)")
