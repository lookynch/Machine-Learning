# Übung 01 – KNN | Aufgabe 1: LÖSUNG
# ==================================

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "wine.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, [0, 6]]            # alcohol, flavanoids
y = data[:, -1].astype(int)    # Label (letzte Spalte)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=0
)

clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=7)),
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.3f}")
