# Übung 11 – Support Vector Regression (SVR) | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import r2_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus.csv")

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

# Aufgabe c) SVR(kernel="rbf", C=10, epsilon=0.1) fitten, R^2 auf Test ausgeben
# --- LÖSUNG ---
epsilon = 0.1
modell = SVR(kernel="rbf", C=10, epsilon=epsilon)
modell.fit(X_train, y_train)
r2 = r2_score(y_test, modell.predict(X_test))
print(f"R^2 (Test): {r2:.3f}")

# Aufgabe d) Vorhersagekurve über den x-Bereich + Datenpunkte als Scatter
# --- LÖSUNG ---
x_line = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
y_line = modell.predict(x_line)

plt.figure(figsize=(9, 5))
plt.scatter(X, y, alpha=0.6, s=20, label="Daten")
plt.plot(x_line, y_line, color="red", label="SVR-Vorhersage")

# Aufgabe e) epsilon-Schlauch um die Vorhersagekurve einzeichnen
# --- LÖSUNG ---
plt.fill_between(x_line.ravel(), y_line - epsilon, y_line + epsilon,
                 color="red", alpha=0.2, label=f"epsilon-Schlauch (±{epsilon})")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Support Vector Regression (RBF-Kernel)")
plt.legend()
plt.tight_layout()

plt.show()
