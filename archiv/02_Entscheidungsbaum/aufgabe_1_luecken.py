# Übung 02 – Entscheidungsbaum | Aufgabe 1: Lücken füllen
# =======================================================
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert.

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Daten aus CSV laden (Breast Cancer: Merkmale + target in der letzten Spalte)
# ============================================================================
CSV_PATH = os.path.join(os.path.dirname(__file__), "breast_cancer.csv")



data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]              # alle Merkmalsspalten
y = data[:, -1].astype(int)   # Label (letzte Spalte)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=0
)

# Modell trainieren
# =================
clf = DecisionTreeClassifier(max_depth=2, random_state=0)   # ? -> Baumtiefe, z. B. 3
clf.fit(X_train, y_train)             # ? -> Trainingsdaten
y_pred = clf.predict(X_test)   # ? -> Testmerkmale

acc = accuracy_score(y_test, y_pred)   # ? -> wahre Labels, Vorhersage
print(f"Accuracy (Test): {acc:.3f}")
print(f"Tatsächliche Baumtiefe: {clf.get_depth()}")
