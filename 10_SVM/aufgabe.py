# Übung 10 – Support Vector Machine (SVM) | AUFGABE
# ============================================================
# Datensatz: monde.csv
#   Spalte 0: x1        ->  Merkmal
#   Spalte 1: x2        ->  Merkmal
#   Spalte 2: label     ->  Ziel y (letzte Spalte, 0 oder 1)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen.
#
# Aufgabe a) Lies die Daten aus monde.csv ein. Bilde X aus den ersten beiden
#            Spalten (Form (n, 2)) und y aus der letzten Spalte (als int).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Erzeuge zwei SVMs: SVC(kernel="linear") und
#            SVC(kernel="rbf", gamma="scale"). Fitte beide auf den Trainingsdaten
#            und gib jeweils die Test-Genauigkeit (accuracy_score) aus.
#            Welches Modell ist besser? (Die Monde sind nicht linear trennbar.)
# Aufgabe d) Plotte für beide Modelle die Entscheidungsgrenze mit
#            DecisionBoundaryDisplay.from_estimator (aus sklearn.inspection) in
#            zwei nebeneinander liegenden Subplots. Lege die Datenpunkte per
#            Scatter (nach Klasse eingefärbt) darüber.
# Aufgabe e) Variiere bei der RBF-SVM den Parameter gamma (z.B. [0.1, 1, 30]).
#            Fitte je ein Modell und gib die Test-Genauigkeit aus.
#            Leitfrage: Was passiert bei sehr kleinem bzw. sehr großem gamma
#            (Unter- vs. Überanpassung)?
#
# Tipp: SVC aus sklearn.svm; accuracy_score aus sklearn.metrics;
#       DecisionBoundaryDisplay aus sklearn.inspection.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "monde.csv")

# ab hier selbst schreiben ...
