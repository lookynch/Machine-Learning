# Übung 15 – Kreuzvalidierung & GridSearch | AUFGABE
# ============================================================
# Datensatz: wein.csv
#   Spalten 0..12: 13 chemische Merkmale des Weins
#   Spalte 13:     target  ->  Ziel y (letzte Spalte, Weinsorte 0/1/2)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; für Auswertung die fertigen Funktionen nutzen.
#
# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X aus allen Spalten außer
#            der letzten und y aus der letzten Spalte (als int).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Baue eine Pipeline aus StandardScaler und SVC() (Schritt "svc").
#            Bewerte sie mit cross_val_score(pipe, X_train, y_train, cv=5) und
#            gib Mittelwert (np.mean) und Standardabweichung (np.std) der
#            CV-Genauigkeit aus. Warum ist Skalierung vor einer SVM sinnvoll?
# Aufgabe d) Lass GridSearchCV über ein kleines Gitter auf den Trainingsdaten
#            laufen (cv=5):
#               svc__C     in [0.1, 1, 10, 100]
#               svc__gamma in ["scale", 0.01, 0.1, 1]
#            Gib best_params_ und best_score_ aus.
# Aufgabe e) Werte das beste Modell (grid.best_estimator_) auf den Testdaten aus
#            und gib die Test-Genauigkeit (accuracy_score) aus.
#            Optionaler Plot: mittlere CV-Genauigkeit in Abhängigkeit von C.
#
# Tipp: Pipeline aus sklearn.pipeline, StandardScaler aus sklearn.preprocessing,
#       SVC aus sklearn.svm, cross_val_score/GridSearchCV aus
#       sklearn.model_selection, accuracy_score aus sklearn.metrics.
#       Bei einer Pipeline mit Schritt "svc" heißen die Parameter "svc__C"/"svc__gamma".
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# ab hier selbst schreiben ...
