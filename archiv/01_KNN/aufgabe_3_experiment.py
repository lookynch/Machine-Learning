# Übung 01 – KNN | Aufgabe 3: Experiment
# ======================================
# Untersuche den Einfluss von k und der Gewichtung (weights) auf die Genauigkeit.
# Die Kurve für weights="uniform" ist vorgegeben. Ergänze die zweite Kurve (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "wine.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, [0, 6]]            # alcohol, flavanoids
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

neighbors = np.arange(1, 50 + 1)

plt.figure()

# Kurve 1: gleichgewichtete Nachbarn
scores = []
for k in neighbors:
    clf = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights="uniform")),
    ])
    clf.fit(X_train, y_train)
    scores.append(accuracy_score(y_test, clf.predict(X_test)))
plt.plot(neighbors, scores, "o-", markersize=3, label="weights=uniform")
print(f"uniform : beste Accuracy {max(scores):.3f} bei k={neighbors[int(np.argmax(scores))]}")

# Kurve 2: nach Distanz gewichtete Nachbarn
# TODO: dieselbe Schleife für weights="distance" bauen, plotten und bestes k ausgeben

plt.xlabel("k (Anzahl Nachbarn)")
plt.ylabel("Accuracy (Testdaten)")
plt.title("KNN auf Wine – Einfluss von k und weights")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
