# Übung 01 – KNN | Aufgabe 2: LÖSUNG
# ==================================

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "wine.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, [0, 6]]            # alcohol, flavanoids
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=7)),
])
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# a) Konfusionsmatrix von Hand
# ============================
y_test = list(y_test)
matrix = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]   # 3 Klassen -> 3x3, initial 0
for i in range(len(y_test)):
    matrix[y_pred[i]][y_test[i]] += 1

print("Eigene Matrix:")
print(np.array(matrix))

# b) Vergleich mit sklearn
# ========================
print("sklearn-Matrix:")
print(confusion_matrix(y_test, y_pred))
