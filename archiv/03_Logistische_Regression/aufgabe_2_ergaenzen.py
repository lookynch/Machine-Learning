# Übung 03 – Logistische Regression | Aufgabe 2: Code ergänzen
# ============================================================
# Sigmoid und Gradient sind vorgegeben. Ergänze Trainingsschleife und Auswertung.

import os
import numpy as np
from sklearn.model_selection import train_test_split

CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1
x = data[mask, 2]                          # petal length
y = (data[mask, -1] == 2).astype(float)
X_ext = np.column_stack([np.ones(x.shape[0]), x])
X_train, X_test, y_train, y_test = train_test_split(X_ext, y, test_size=0.3, random_state=42)

# Vorgegeben: Modellfunktionen
p = lambda beta, X: 1 / (1 + np.exp(-(X @ beta)))
grad_beta = lambda beta, X, y: X.T @ (y - p(beta, X))

rng = np.random.default_rng(0)
beta = rng.standard_normal(X_train.shape[1])
eta = 0.05
max_iter = 5000

# a) Trainingsschleife (Gradient Ascent)
# ======================================
# TODO: max_iter Iterationen; in jedem Schritt beta aktualisieren:
#       beta = beta + eta * grad_beta(beta, X_train, y_train)

# b) Auswertung auf den Testdaten
# ===============================
# TODO: y_pred_test berechnen (Wahrscheinlichkeit >= 0.5 -> Klasse 1)
# TODO: test_acc als Anteil korrekter Vorhersagen berechnen
y_pred_test = None
test_acc = None

print(f"Test accuracy: {test_acc}")
print(f"beta: {beta}")
