# Übung 04 – Regression | Aufgabe 1: Code ergänzen (sklearn)
# ==========================================================
# Ergänze die mit TODO markierten Stellen.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, FunctionTransformer
from sklearn.compose import ColumnTransformer

CSV_PATH = os.path.join(os.path.dirname(__file__), "data_regression.csv")

# Abschnitt 1: Daten laden
# ------------------------
# Datei "data_regression.csv": Spalten index (unwichtig), x, y – mit Kopfzeile.
data = None   # TODO: mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1) laden
X_loaded = data[:, 1:2]
Y_loaded = data[:, 2:3]

# Abschnitt 2: Feature-Matrix (Polynom Grad 3 + Kosinus)
# ------------------------------------------------------
feature_transformer = ColumnTransformer([
    ("poly", PolynomialFeatures(degree=3, include_bias=True), [0]),
    ("cos", FunctionTransformer(np.cos, validate=False), [0]),
])
X = feature_transformer.fit_transform(X_loaded)
Y = Y_loaded

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size=0.8, random_state=28)

# Abschnitt 3: Modell
# -------------------
model = LinearRegression(fit_intercept=False)   # Bias steckt schon in den Features
model.fit(X_train, Y_train)
print("Koeffizienten:\n", model.coef_)

# Abschnitt 4: Evaluation
# -----------------------
# Summe der quadrierten Residuen auf den Testdaten.
ssr = None   # TODO: np.sum((Y_test - model.predict(X_test)) ** 2)
print(f"SSR (Test): {ssr}")

# Abschnitt 5: Visualisierung
# ---------------------------
X_q = np.linspace(-2, 2, 300).reshape(-1, 1)
Y_hat = model.predict(feature_transformer.transform(X_q))
plt.figure()
plt.plot(X_loaded, Y_loaded, "ok", markersize=3, alpha=0.5, label="Daten")
plt.plot(X_q, Y_hat, "-b", lw=2, label="Fit (Grad 3 + cos)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Polynomiale Regression (sklearn)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
