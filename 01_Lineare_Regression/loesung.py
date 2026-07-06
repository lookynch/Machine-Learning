# Übung 01 – Lineare Regression | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

CSV_PATH = os.path.join(os.path.dirname(__file__), "miete.csv")

# Aufgabe a) Daten einlesen, X (n, 1) und y (n,) bilden
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, 0].reshape(-1, 1)   # Wohnfläche als Spaltenvektor
y = data[:, 1]                  # Miete

# Aufgabe b) Train/Test-Split (test_size=0.3, random_state=0)
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Aufgabe c) LinearRegression erzeugen und auf Trainingsdaten fitten
# --- LÖSUNG ---
model = LinearRegression()
model.fit(X_train, y_train)

# Aufgabe d) Vorhersage + Bewertung (R^2, MSE) + Koeffizienten ausgeben
# --- LÖSUNG ---
y_pred = model.predict(X_test)
print(f"R^2:              {r2_score(y_test, y_pred):.3f}")
print(f"MSE:              {mean_squared_error(y_test, y_pred):.1f}")
print(f"Steigung (coef_): {model.coef_[0]:.2f} Euro/m^2")
print(f"Achsenabschnitt:  {model.intercept_:.2f} Euro")

# Aufgabe e) Plot 1: Streudiagramm + Fit-Gerade ; Plot 2: Residuenplot
# --- LÖSUNG ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.scatter(X_test, y_test, alpha=0.7, label="Testdaten")
x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
ax1.plot(x_line, model.predict(x_line), color="red", label="Regressionsgerade")
ax1.set_xlabel("Wohnfläche (m²)")
ax1.set_ylabel("Miete (€)")
ax1.set_title("Lineare Regression")
ax1.legend()

residuen = y_test - y_pred
ax2.scatter(y_pred, residuen, alpha=0.7)
ax2.axhline(0, color="red", linestyle="--")
ax2.set_xlabel("Vorhergesagte Miete (€)")
ax2.set_ylabel("Residuum (€)")
ax2.set_title("Residuenplot")

plt.tight_layout()
plt.show()
