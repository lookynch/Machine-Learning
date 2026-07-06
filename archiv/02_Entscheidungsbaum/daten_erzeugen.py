# Erzeugt breast_cancer.csv und diabetes.csv aus sklearn-Datensätzen.
# ===================================================================
# Jeweils: alle Merkmale + target (letzte Spalte), mit Kopfzeile.
# Ausführen mit:  python daten_erzeugen.py

import os
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes

here = os.path.dirname(__file__)

# Klassifikation
bc = load_breast_cancer()
data = np.column_stack([bc.data, bc.target])
np.savetxt(os.path.join(here, "breast_cancer.csv"), data, delimiter=",",
           header=",".join(list(bc.feature_names) + ["target"]), comments="", fmt="%.6g")
print(f"breast_cancer.csv: {data.shape}")

# Regression
db = load_diabetes()
data = np.column_stack([db.data, db.target])
np.savetxt(os.path.join(here, "diabetes.csv"), data, delimiter=",",
           header=",".join(list(db.feature_names) + ["target"]), comments="", fmt="%.6g")
print(f"diabetes.csv: {data.shape}")
