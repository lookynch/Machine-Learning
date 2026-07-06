# Übung 04 – Regression | Aufgabe 2: Lücken füllen (von Hand)
# ===========================================================
# Lineare Regression über die Normalengleichung, ohne sklearn-Modell.
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert.

import os
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = os.path.join(os.path.dirname(__file__), "data_regression.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
x = data[:, 1]
y = data[:, 2]

# Feature-Matrix von Hand: Bias, x, x^2, x^3, cos(x)
# ==================================================
X = np.column_stack([
    np.ones_like(x),
    x,
    x ** ?,        # ? -> Exponent des quadratischen Terms
    x ** ?,        # ? -> Exponent des kubischen Terms
    np.cos(x),
])

# Normalengleichung:  beta = (X^T X)^(-1) X^T y
# =============================================
beta = np.linalg.inv(?.T @ ?) @ ?.T @ ?   # ? -> passende Matrix X bzw. Vektor y einsetzen

# Vorhersage und Gütemaß
# ======================
y_hat = X @ beta
ssr = np.sum((y - y_hat) ** 2)
print("beta:", beta)
print(f"SSR: {ssr:.2f}")

# Plot
# ====
order = np.argsort(x)
plt.figure()
plt.plot(x, y, "ok", markersize=3, alpha=0.5, label="Daten")
plt.plot(x[order], y_hat[order], "-r", lw=2, label="Fit (Normalengleichung)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Lineare Regression von Hand (Grad 3 + cos)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
