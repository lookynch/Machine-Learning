# Übung 01 – Lineare Regression | AUFGABE
# ============================================================
# Datensatz: miete.csv
#   Spalte 0: wohnflaeche (m^2)   ->  Merkmal X
#   Spalte 1: miete (Euro)        ->  Ziel y  (letzte Spalte)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Aufgabe a) Lies die Daten aus miete.csv ein. Bilde X (Wohnfläche, Form (n, 1))
#            und y (Miete, Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# Aufgabe c) Erzeuge ein LinearRegression-Modell und fitte es auf den Trainingsdaten.
# Aufgabe d) Sag die Testdaten vorher. Gib R^2 (r2_score) und den mittleren
#            quadratischen Fehler (mean_squared_error) aus. Gib außerdem Steigung
#            (model.coef_) und Achsenabschnitt (model.intercept_) aus.
# Aufgabe e) Plot 1: Streudiagramm der Testdaten (Wohnfläche vs. Miete) plus die
#            gefittete Gerade (nutze np.linspace für die x-Werte der Geraden).
#            Plot 2: Residuenplot (Vorhersage auf x-Achse, Residuum y_test - y_pred
#            auf y-Achse) mit einer waagerechten Linie bei 0 (plt.axhline).
#
# Tipp: LinearRegression aus sklearn.linear_model; r2_score & mean_squared_error
#       aus sklearn.metrics; X mit reshape(-1, 1) in Form (n, 1) bringen.
# ============================================================
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import 


data =np.genfromtxt("miete.csv", delimiter=",", skip_header=1)

X = data[:, 0]
y = data[:, -1]

X_train, X_test, y_train, y_test = 

