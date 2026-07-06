# Übung 03 – Regularisierung | AUFGABE
# ============================================================
# Datensatz: diabetes.csv
#   Spalten 0..9: 10 medizinische Merkmale (age, sex, bmi, bp, s1..s6)
#   letzte Spalte: target (Maß für den Krankheitsfortschritt)  ->  Ziel y
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Ziel: Vergleiche eine unregularisierte lineare Regression mit den
#       regularisierten Verfahren Ridge (L2) und Lasso (L1).
#
# Aufgabe a) Lies die Daten aus diabetes.csv ein. Bilde X (alle Spalten außer
#            der letzten) und y (letzte Spalte).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# Aufgabe c) Baue eine Baseline: eine Pipeline aus StandardScaler und
#            LinearRegression, fitte sie und gib das R^2 (r2_score) auf den
#            Testdaten aus.
# Aufgabe d) Baue je eine Pipeline aus StandardScaler und Ridge(alpha=1.0)
#            sowie StandardScaler und Lasso(alpha=0.1). Fitte beide und gib
#            jeweils das R^2 auf den Testdaten aus. Gib beim Lasso zusätzlich
#            die Anzahl der Koeffizienten != 0 aus
#            (np.sum(model[-1].coef_ != 0)).
# Aufgabe e) Plot: Koeffizienten-Pfad des Lasso. Fitte für alphas =
#            np.logspace(-2, 2, 30) jeweils ein Lasso (in Pipeline mit
#            StandardScaler), sammle die Koeffizienten (model[-1].coef_) und
#            plotte alle Koeffizienten gegen alpha (plt.plot, x-Achse
#            logarithmisch: plt.xscale("log")).
#
# Tipp: LinearRegression, Ridge, Lasso aus sklearn.linear_model; StandardScaler
#       aus sklearn.preprocessing; Pipeline aus sklearn.pipeline;
#       r2_score aus sklearn.metrics. Auf das letzte Pipeline-Element (den
#       Schätzer) greifst du mit model[-1] zu.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")

# ab hier selbst schreiben ...
