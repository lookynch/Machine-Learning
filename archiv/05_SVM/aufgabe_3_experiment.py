# Übung 05 – SVM | Aufgabe 3: Experiment
# ======================================
# Vergleiche Kernel und Regularisierung C anhand von Test-Accuracy und
# Anzahl der Support-Vektoren. Ergänze die Anzahl der Support-Vektoren (TODO).

import os
import numpy as np
from sklearn import svm
from sklearn.model_selection import train_test_split

CSV_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
mask = data[:, -1] >= 1
X = data[mask][:, [2, 3]]
y = (data[mask, -1] == 2).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

print(f"{'kernel':8s} {'C':>6s} {'Test-Acc':>9s} {'#SV':>5s}")
for kernel in ["linear", "rbf", "poly"]:
    for C in [0.1, 1, 10]:
        clf = svm.SVC(kernel=kernel, C=C)
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        n_sv = None   # TODO: Anzahl der Support-Vektoren bestimmen (len(clf.support_))
        print(f"{kernel:8s} {C:6.1f} {acc:9.3f} {str(n_sv):>5s}")
