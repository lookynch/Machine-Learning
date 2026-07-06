# Übung 11 – Support Vector Regression (SVR) | AUFGABE
# ============================================================
# Datensatz: sinus.csv
#   Spalte 0: x   ->  Merkmal X
#   Spalte 1: y   ->  Ziel y (letzte Spalte)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modell mit sklearn fitten; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen.
#
# Aufgabe a) Lies die Daten aus sinus.csv ein. Bilde X (Form (n, 1))
#            und y (Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# Aufgabe c) Erzeuge eine SVR(kernel="rbf", C=10, epsilon=0.1), fitte sie auf
#            den Trainingsdaten und gib das Bestimmtheitsmaß R^2 (r2_score) auf
#            den Testdaten aus.
# Aufgabe d) Plotte die Vorhersagekurve des Modells über den gesamten x-Bereich
#            (nutze np.linspace(x_min, x_max, 300) als x-Werte) und lege die
#            Datenpunkte als Streudiagramm darüber.
# Aufgabe e) Zeichne den epsilon-Schlauch um die Vorhersagekurve ein, also den
#            Bereich [Vorhersage - epsilon, Vorhersage + epsilon]. Nutze dafür
#            plt.fill_between(x_line, y_line - epsilon, y_line + epsilon, alpha=0.2).
#            Verwende epsilon als Variable (denselben Wert wie im Modell).
#
# Tipp: SVR aus sklearn.svm; r2_score aus sklearn.metrics;
#       X mit reshape(-1, 1) in Form (n, 1) bringen.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus.csv")

# ab hier selbst schreiben ...
