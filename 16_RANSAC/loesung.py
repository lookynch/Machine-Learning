# Übung 16 – RANSAC | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, RANSACRegressor

CSV_PATH = os.path.join(os.path.dirname(__file__), "ausreisser.csv")

# Aufgabe a) Daten einlesen, X (n, 1) und y (n,) bilden
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, 0].reshape(-1, 1)   # Merkmal als Spaltenvektor
y = data[:, 1]                  # Ziel

# Aufgabe b) LinearRegression und RANSACRegressor auf allen Daten fitten
# --- LÖSUNG ---
lin = LinearRegression()
lin.fit(X, y)

ransac = RANSACRegressor(random_state=0)
ransac.fit(X, y)

# Aufgabe c) Koeffizienten beider Modelle ausgeben (wahre Steigung = 1.1)
# --- LÖSUNG ---
print("wahre Steigung: 1.100")
print(f"LinearRegression:  Steigung = {lin.coef_[0]:.3f}   "
      f"Achsenabschnitt = {lin.intercept_:.3f}")
print(f"RANSAC:            Steigung = {ransac.estimator_.coef_[0]:.3f}   "
      f"Achsenabschnitt = {ransac.estimator_.intercept_:.3f}")
print("-> RANSAC liegt deutlich näher an der wahren Steigung 1.1, weil es die "
      "Ausreißer ignoriert.")

# Aufgabe d) Inlier-Maske holen, Inlier und Outlier verschieden einfärben
# --- LÖSUNG ---
inlier_mask = ransac.inlier_mask_
outlier_mask = ~inlier_mask

plt.figure(figsize=(9, 6))
plt.scatter(X[inlier_mask], y[inlier_mask], color="steelblue",
            alpha=0.7, label="Inlier")
plt.scatter(X[outlier_mask], y[outlier_mask], color="orange",
            alpha=0.9, marker="x", label="Outlier")

# Aufgabe e) Beide Regressionsgeraden einzeichnen (LinearRegression vs. RANSAC)
# --- LÖSUNG ---
x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
plt.plot(x_line, lin.predict(x_line), color="red", linewidth=2,
         label="LinearRegression (alle Punkte)")
plt.plot(x_line, ransac.predict(x_line), color="green", linewidth=2,
         label="RANSAC (robust)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("RANSAC vs. gewöhnliche lineare Regression bei Ausreißern")
plt.legend()

plt.show()
