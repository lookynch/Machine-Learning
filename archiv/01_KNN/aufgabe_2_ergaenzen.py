# Übung 01 – KNN | Aufgabe 2: Code ergänzen
# =========================================
# Der Code bis zur Vorhersage ist vorgegeben. Ergänze die mit TODO markierten Stellen.

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

CSV_PATH = os.path.join(os.path.dirname(__file__), "wine.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, [0, 6]]            # alcohol, flavanoids
y = data[:, -1].astype(int)    # Label (letzte Spalte)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=7)),
])
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Aufgabe a) Konfusionsmatrix von Hand
# ====================================
# Der Wine-Datensatz hat 3 Klassen (0, 1, 2).
# Lege eine 3x3-Matrix (initial überall 0) an und zähle für jeden Testpunkt
# den Eintrag matrix[vorhergesagte_klasse][wahre_klasse] um eins hoch.
y_test = list(y_test)   # in Python-Liste umwandeln

matrix = None   # TODO: 3x3-Matrix mit Nullen anlegen (z. B. verschachtelte Liste)

# TODO: Schleife über alle Testpunkte, passenden Eintrag hochzählen

print("Eigene Matrix:")
print(np.array(matrix))

# Aufgabe b) Vergleich mit sklearn
# ================================
# TODO: dieselbe Matrix mit confusion_matrix(...) berechnen und ausgeben
