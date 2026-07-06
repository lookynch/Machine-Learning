# Übung 05 – Klassifikationsmetriken | AUFGABE
# ============================================================
# Datensatz: wein.csv
#   Spalten 0..12: 13 chemische Merkmale des Weins  ->  Merkmale X
#   letzte Spalte: target (Weinsorte 0/1/2)         ->  Ziel y
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X (alle Spalten außer der
#            letzten, Form (n, 13)) und y (letzte Spalte als int, Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Baue eine Pipeline aus StandardScaler und
#            LogisticRegression(max_iter=5000), fitte sie auf den Trainingsdaten
#            und sag die Testdaten vorher.
# Aufgabe d) Gib die Treffergenauigkeit (accuracy_score) aus UND gib den
#            classification_report(y_test, y_pred) aus (Precision/Recall/F1).
# Aufgabe e) Berechne die Konfusionsmatrix mit confusion_matrix und stelle sie
#            mit ConfusionMatrixDisplay grafisch dar.
#
# Tipp: LogisticRegression aus sklearn.linear_model; StandardScaler aus
#       sklearn.preprocessing; Pipeline aus sklearn.pipeline (oder make_pipeline);
#       accuracy_score, classification_report, confusion_matrix und
#       ConfusionMatrixDisplay aus sklearn.metrics.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# ab hier selbst schreiben ...
