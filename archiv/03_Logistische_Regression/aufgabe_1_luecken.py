# Übung 03 – Logistische Regression | Aufgabe 1: Lücken füllen
# ============================================================
# Logistische Regression "von Hand" mit Gradient Ascent.
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert.

import os
import numpy as np
import matplotlib.pyplot as plt

# Daten aus CSV laden (Iris: 4 Merkmale + target in der letzten Spalte)
# =====================================================================
CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")

data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1                          # nur Klassen 1 und 2 behalten
x = data[mask, 2]                                # petal length (Merkmal Index 2)
y = (data[mask, -1] == 2).astype(float)          # Klasse 2 -> 1, Klasse 1 -> 0

# Designmatrix mit Bias-Spalte (Einsen)
X_ext = np.column_stack([np.ones(x.shape[0]), x])
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_ext, y, test_size=0.3, random_state=42
)

# Modell: Sigmoid und Gradient der Log-Likelihood
# ===============================================
p = lambda beta, X: 1 / (1 + np.exp(-(? @ ?)))   # ? -> Designmatrix, Parametervektor
grad_beta = lambda beta, X, y: X.T @ (y - ?)     # ? -> Modellwahrscheinlichkeit p(beta, X)

# Training per Gradient Ascent
# ============================
rng = np.random.default_rng(0)
beta = rng.standard_normal(X_train.shape[1])
eta = 0.05        # Lernrate
max_iter = 5000

for i in range(max_iter):
    beta = beta + ? * grad_beta(beta, X_train, y_train)   # ? -> Lernrate

# Auswertung
# ==========
y_pred_test = (p(beta, X_test) >= 0.5).astype(float)
test_acc = np.mean(y_pred_test == y_test)
print(f"Test accuracy: {test_acc:.3f}")
print(f"beta: intercept={beta[0]:.3f}, slope={beta[1]:.3f}")

# Plot: Sigmoid-Kurve über den Testdaten
# =======================================
plt.figure()
jitter = rng.uniform(-0.03, 0.03, len(y_test))
plt.scatter(X_test[:, 1], y_test + jitter, c=y_test, cmap="coolwarm", alpha=0.7)
x_line = np.linspace(X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5, 200)
X_line = np.column_stack([np.ones(len(x_line)), x_line])
plt.plot(x_line, p(beta, X_line), "g-", lw=2, label="P(Klasse 2)")
plt.xlabel("petal length (cm)")
plt.ylabel("Klasse / Wahrscheinlichkeit")
plt.title(f"Logistische Regression (von Hand) – Acc = {test_acc:.2%}")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
