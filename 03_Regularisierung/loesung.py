# Übung 03 – Regularisierung | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")

# Aufgabe a) Daten einlesen, X (alle Spalten außer letzter) und y (letzte)
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]   # 10 Merkmale
y = data[:, -1]    # target

# Aufgabe b) Train/Test-Split (test_size=0.3, random_state=0)
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Aufgabe c) Baseline: StandardScaler + LinearRegression, R^2 auf Test
# --- LÖSUNG ---
baseline = Pipeline([
    ("scaler", StandardScaler()),
    ("lin", LinearRegression()),
])
baseline.fit(X_train, y_train)
r2_baseline = r2_score(y_test, baseline.predict(X_test))
print(f"Baseline (LinearRegression):  R^2 = {r2_baseline:.3f}")

# Aufgabe d) Ridge(alpha=1.0) und Lasso(alpha=0.1) fitten, R^2 ausgeben;
#            beim Lasso Anzahl der Koeffizienten != 0
# --- LÖSUNG ---
ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge(alpha=1.0)),
])
ridge.fit(X_train, y_train)
r2_ridge = r2_score(y_test, ridge.predict(X_test))
print(f"Ridge (alpha=1.0):            R^2 = {r2_ridge:.3f}")

lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", Lasso(alpha=0.1)),
])
lasso.fit(X_train, y_train)
r2_lasso = r2_score(y_test, lasso.predict(X_test))
anzahl_aktiv = np.sum(lasso[-1].coef_ != 0)
print(f"Lasso (alpha=0.1):            R^2 = {r2_lasso:.3f}   "
      f"aktive Koeffizienten: {anzahl_aktiv} von {X.shape[1]}")

# Aufgabe e) Koeffizienten-Pfad des Lasso über verschiedene alphas
# --- LÖSUNG ---
alphas = np.logspace(-2, 2, 30)
koeffizienten = []
for a in alphas:
    modell = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(alpha=a, max_iter=10000)),
    ])
    modell.fit(X_train, y_train)
    koeffizienten.append(modell[-1].coef_)
koeffizienten = np.array(koeffizienten)   # Form (len(alphas), n_features)

plt.figure(figsize=(9, 6))
for j in range(koeffizienten.shape[1]):
    plt.plot(alphas, koeffizienten[:, j], label=f"Merkmal {j}")
plt.xscale("log")
plt.xlabel("alpha (Regularisierungsstärke, log-Skala)")
plt.ylabel("Koeffizient")
plt.title("Lasso: Koeffizienten-Pfad")
plt.axhline(0, color="black", linewidth=0.8)
plt.legend(fontsize=8, ncol=2)

plt.show()
