# Übung 02 – Polynomiale Regression | AUFGABE
# ============================================================
# Datensatz: sinus_daten.csv
#   Spalte 0: x   ->  Merkmal X
#   Spalte 1: y   ->  Ziel y  (letzte Spalte)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Ziel: Verstehe Unter- und Überanpassung (Underfitting/Overfitting) am
#       Beispiel der polynomialen Regression mit verschiedenen Polynomgraden.
#
# Aufgabe a) Lies die Daten aus sinus_daten.csv ein. Bilde X (Form (n, 1))
#            und y (Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# Aufgabe c) Baue für jeden Grad in [1, 3, 9] eine Pipeline aus
#            PolynomialFeatures(degree=grad) und LinearRegression, fitte sie
#            auf den Trainingsdaten und gib jeweils den mittleren quadratischen
#            Fehler (mean_squared_error) auf Trainings- UND Testdaten aus.
# Aufgabe d) Plot: Streudiagramm aller Datenpunkte plus für jeden Grad die
#            gefittete Kurve (nutze np.linspace für die x-Werte der Kurven).
# Aufgabe e) Leitfrage (als Kommentar/print beantworten): Welcher Grad
#            unterschätzt den Zusammenhang (Unteranpassung), welcher passt sich
#            zu stark an das Rauschen an (Überanpassung)? Begründe mit den
#            Train-/Test-MSE-Werten.
#
# Tipp: Pipeline aus sklearn.pipeline; PolynomialFeatures aus
#       sklearn.preprocessing; LinearRegression aus sklearn.linear_model;
#       mean_squared_error aus sklearn.metrics; X mit reshape(-1, 1) formen.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "sinus_daten.csv")

# ab hier selbst schreiben ...
