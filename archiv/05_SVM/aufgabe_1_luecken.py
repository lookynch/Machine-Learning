# Übung 05 – SVM | Aufgabe 1: Lücken füllen
# =========================================
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

# Daten aus CSV laden (Iris: 4 Merkmale + target in der letzten Spalte)
# =====================================================================
CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1                          # nur Klassen 1 & 2
# Merkmale: petal length (Index 2) und petal width (Index 3)
X = data[mask][:, [2, ?]]                        # ? -> Index des zweiten Merkmals
y = (data[mask, -1] == 2).astype(int)            # versicolor -> 0, virginica -> 1

# Modell
# ======
clf = svm.SVC(kernel=?, C=?)   # ? -> Kernel (z. B. "rbf"), Regularisierung C (z. B. 1)
clf.fit(?, ?)                  # ? -> Merkmale, Labels

# Entscheidungsgrenze, Margins und Support-Vektoren plotten (vorgegeben)
# =====================================================================
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contour(xx, yy, Z, levels=[-1, 0, 1], linestyles=["--", "-", "--"], colors="k")
for c in [0, 1]:
    plt.scatter(X[y == c, 0], X[y == c, 1], s=30, edgecolors="k", label=f"Klasse {c}")
plt.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1],
            s=120, facecolors="none", edgecolors="r", linewidths=1.5, label="Support-Vektoren")
plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")
plt.title("SVM auf Iris – Grenze, Margins, Support-Vektoren")
plt.legend(loc="upper left")
plt.show()
