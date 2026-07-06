# Übung 01 – KNN | Aufgabe 1: Lücken füllen
# =========================================
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert,
# sodass das Skript fehlerfrei läuft und am Ende eine Accuracy ausgibt.

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Daten aus CSV laden (Wine: 13 Merkmale, target in der letzten Spalte)
# =====================================================================
CSV_PATH = os.path.join(os.path.dirname(__file__), "wine.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
# Zwei Merkmale nutzen: "alcohol" (Index 0) und "flavanoids" (Index 6)
X = data[:, [0, ?]]            # ? -> Index des zweiten Merkmals
y = data[:, ?].astype(int)     # ? -> Spaltenindex des Labels (letzte Spalte)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=?, random_state=0   # ? -> wonach soll geschichtet werden?
)

# Modell: Pipeline aus Standardisierung + KNN
# ===========================================
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=?)),   # ? -> Anzahl Nachbarn, z. B. 7
])

clf.fit(?, ?)             # ? -> Trainingsmerkmale, Trainingslabels
y_pred = clf.predict(?)   # ? -> Testmerkmale

acc = accuracy_score(?, ?)   # ? -> wahre Testlabels, Vorhersage
print(f"Accuracy: {acc:.3f}")
