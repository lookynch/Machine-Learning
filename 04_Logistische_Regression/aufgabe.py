# Übung 04 – Logistische Regression | AUFGABE
# ============================================================
# Datensatz: zwei_klassen.csv
#   Spalte 0: x1     ->  Merkmal 1
#   Spalte 1: x2     ->  Merkmal 2
#   Spalte 2: label  ->  Klasse 0/1  (letzte Spalte)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Aufgabe a) Lies die Daten aus zwei_klassen.csv ein. Bilde X (die ersten beiden
#            Spalten, Form (n, 2)) und y (letzte Spalte als int, Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Baue eine Pipeline aus StandardScaler und LogisticRegression und
#            fitte sie auf den Trainingsdaten.
# Aufgabe d) Sag die Testdaten vorher und gib die Treffergenauigkeit
#            (accuracy_score) auf den Testdaten aus.
# Aufgabe e) Zeichne die Entscheidungsgrenze mit
#            DecisionBoundaryDisplay.from_estimator und lege die Testpunkte per
#            Scatter (nach Klasse gefärbt) darüber.
#
# Tipp: LogisticRegression aus sklearn.linear_model; StandardScaler aus
#       sklearn.preprocessing; Pipeline aus sklearn.pipeline (oder make_pipeline);
#       accuracy_score aus sklearn.metrics; DecisionBoundaryDisplay aus
#       sklearn.inspection.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "zwei_klassen.csv")

# ab hier selbst schreiben ...
