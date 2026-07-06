# Übung 02 – Polynomiale Regression | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus_daten.csv")

# Aufgabe a) Daten einlesen, X (n, 1) und y (n,) bilden
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, 0].reshape(-1, 1)   # Merkmal als Spaltenvektor
y = data[:, 1]                  # Ziel

# Aufgabe b) Train/Test-Split (test_size=0.3, random_state=0)
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Aufgabe c) Für jeden Grad Pipeline bauen, fitten, Train-/Test-MSE ausgeben
# --- LÖSUNG ---
grade = [1, 3, 9]
modelle = {}
for grad in grade:
    modell = Pipeline([
        ("poly", PolynomialFeatures(degree=grad)),
        ("lin", LinearRegression()),
    ])
    modell.fit(X_train, y_train)
    modelle[grad] = modell

    mse_train = mean_squared_error(y_train, modell.predict(X_train))
    mse_test = mean_squared_error(y_test, modell.predict(X_test))
    print(f"Grad {grad}:  Train-MSE = {mse_train:7.3f}   Test-MSE = {mse_test:7.3f}")

# Aufgabe d) Streudiagramm aller Punkte + gefittete Kurve je Grad
# --- LÖSUNG ---
x_line = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
plt.figure(figsize=(9, 6))
plt.scatter(X, y, alpha=0.5, color="gray", label="Datenpunkte")
for grad in grade:
    plt.plot(x_line, modelle[grad].predict(x_line), label=f"Grad {grad}")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Polynomiale Regression – verschiedene Grade")
plt.legend()
plt.ylim(y.min() - 3, y.max() + 3)

# Aufgabe e) Leitfrage: Unter-/Überanpassung
# --- LÖSUNG ---
# Grad 1 hat hohen Train- UND Test-MSE -> das Modell ist zu einfach und
#   unterschätzt den kubischen Zusammenhang -> UNTERANPASSUNG (Underfitting).
# Grad 3 hat niedrigen Train- und Test-MSE -> gute Passform (passt zum echten
#   kubischen Zusammenhang) -> gutes Modell.
# Grad 9 hat sehr kleinen Train-MSE, aber deutlich größeren Test-MSE -> das
#   Modell passt sich an das Rauschen der Trainingsdaten an -> ÜBERANPASSUNG
#   (Overfitting).
print("\nFazit:")
print("  Grad 1 -> Unteranpassung (Modell zu einfach, hoher Fehler überall)")
print("  Grad 3 -> gute Passform (niedriger Train- und Test-Fehler)")
print("  Grad 9 -> Überanpassung (kleiner Train-, aber großer Test-Fehler)")

plt.show()
