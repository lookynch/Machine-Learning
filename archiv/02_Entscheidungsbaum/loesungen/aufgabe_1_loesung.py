# Übung 02 – Entscheidungsbaum | Aufgabe 1: LÖSUNG
# ================================================

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "breast_cancer.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=0
)

clf = DecisionTreeClassifier(max_depth=3, random_state=0)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy (Test): {acc:.3f}")
print(f"Tatsächliche Baumtiefe: {clf.get_depth()}")
