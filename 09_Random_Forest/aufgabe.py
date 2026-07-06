# Übung 09 – Random Forest | AUFGABE
# ============================================================
# Datensatz: brustkrebs.csv (30 Merkmale aus Zellkern-Messungen; Ziel "target"
#            (0 = bösartig, 1 = gutartig) in der letzten Spalte)
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Aufgabe a) Lies die Daten aus brustkrebs.csv ein. Bilde X (alle Spalten außer
#            der letzten) und y (letzte Spalte als int). Lies zusätzlich die
#            Feature-Namen aus der Kopfzeile ein (ohne die letzte Spalte
#            "target"). Tipp: np.genfromtxt(..., dtype=str, max_rows=1).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Fitte einen einzelnen DecisionTreeClassifier(random_state=0) und
#            einen RandomForestClassifier(n_estimators=200, random_state=0).
#            Gib für beide die Test-Accuracy (accuracy_score) aus und vergleiche.
# Aufgabe d) Hole die feature_importances_ des Random Forest. Bestimme mit
#            np.argsort die 10 wichtigsten Merkmale und plotte sie als
#            horizontales Balkendiagramm (plt.barh) mit den Feature-Namen.
# Aufgabe e) Gib ein Kurzfazit als print aus: Der Random Forest ist meist etwas
#            besser bzw. robuster als ein einzelner Entscheidungsbaum.
#
# Tipp: DecisionTreeClassifier aus sklearn.tree; RandomForestClassifier aus
#       sklearn.ensemble; accuracy_score aus sklearn.metrics.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")

# ab hier selbst schreiben ...
