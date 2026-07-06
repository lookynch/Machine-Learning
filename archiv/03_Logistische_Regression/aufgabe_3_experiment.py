# Übung 03 – Logistische Regression | Aufgabe 3: Experiment
# =========================================================
# Einfluss der Lernrate eta auf die Konvergenz (Log-Likelihood pro Iteration).
# Ergänze das Anhängen des aktuellen Log-Likelihood-Werts (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1
x = data[mask, 2]
y = (data[mask, -1] == 2).astype(float)
X_ext = np.column_stack([np.ones(x.shape[0]), x])
X_train, X_test, y_train, y_test = train_test_split(X_ext, y, test_size=0.3, random_state=42)

p = lambda beta, X: 1 / (1 + np.exp(-(X @ beta)))
grad_beta = lambda beta, X, y: X.T @ (y - p(beta, X))
# numerisch stabile Log-Likelihood (mit kleinem eps)
def log_lik(beta, X, y):
    pr = np.clip(p(beta, X), 1e-9, 1 - 1e-9)
    return np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))

max_iter = 2000

plt.figure()
for eta in [0.001, 0.01, 0.1]:
    rng = np.random.default_rng(0)
    beta = rng.standard_normal(X_train.shape[1])
    ll_history = []
    for i in range(max_iter):
        beta = beta + eta * grad_beta(beta, X_train, y_train)
        # TODO: aktuellen Log-Likelihood-Wert log_lik(beta, X_train, y_train) an ll_history anhängen
    plt.plot(ll_history, label=f"eta={eta}")
    acc = np.mean((p(beta, X_test) >= 0.5).astype(float) == y_test)
    print(f"eta={eta}: finale Test-Accuracy {acc:.3f}")

plt.xlabel("Iteration")
plt.ylabel("Log-Likelihood (Training)")
plt.title("Logistische Regression – Einfluss der Lernrate")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# Vergleich (freiwillig): sklearn liefert dasselbe Ergebnis analytisch/optimiert.
# from sklearn.linear_model import LogisticRegression
# clf = LogisticRegression(fit_intercept=False).fit(X_train, y_train)
# print("sklearn Test-Accuracy:", clf.score(X_test, y_test))
