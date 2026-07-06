# Übung 05 – SVM | Aufgabe 2: Code ergänzen
# =========================================
# Das Modell ist trainiert. Ergänze die Visualisierung an den TODO-Stellen.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1
X = data[mask][:, [2, 3]]                 # petal length, petal width
y = (data[mask, -1] == 2).astype(int)

clf = svm.SVC(kernel="rbf", C=1)
clf.fit(X, y)

# a) Gitter über den Merkmalsraum
# ===============================
# TODO: x_min, x_max, y_min, y_max bestimmen (mit etwas Rand, z. B. +/- 0.5)
# TODO: xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01), np.arange(y_min, y_max, 0.01))

# b) Entscheidungsfunktion auf dem Gitter auswerten
# =================================================
# TODO: Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# c) Plot
# =======
plt.figure(figsize=(8, 6))
plt.contour(xx, yy, Z, levels=[-1, 0, 1], linestyles=["--", "-", "--"], colors="k")
for c in [0, 1]:
    plt.scatter(X[y == c, 0], X[y == c, 1], s=30, edgecolors="k", label=f"Klasse {c}")
# TODO: Support-Vektoren hervorheben (clf.support_vectors_), s=120, facecolors="none", edgecolors="r"
plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")
plt.title("SVM auf Iris – Entscheidungsgrenze")
plt.legend(loc="upper left")
plt.show()
