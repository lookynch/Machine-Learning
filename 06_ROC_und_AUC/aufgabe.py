# Übung 06 – ROC und AUC | AUFGABE
# ============================================================
# Datensatz: brustkrebs.csv
#   Spalten 0..29: 30 Merkmale (Zellkern-Eigenschaften)  ->  Merkmale X
#   letzte Spalte: target (0 = bösartig, 1 = gutartig)   ->  Ziel y
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Aufgabe a) Lies die Daten aus brustkrebs.csv ein. Bilde X (alle Spalten außer
#            der letzten, Form (n, 30)) und y (letzte Spalte als int, Form (n,)).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Baue eine Pipeline aus StandardScaler und
#            LogisticRegression(max_iter=5000) und fitte sie auf den
#            Trainingsdaten.
# Aufgabe d) Hole die Wahrscheinlichkeiten der positiven Klasse mit
#            predict_proba(X_test)[:, 1]. Gib die AUC mit
#            roc_auc_score(y_test, y_score) aus und berechne zusätzlich
#            fpr, tpr, thresholds = roc_curve(y_test, y_score).
# Aufgabe e) Zeichne die ROC-Kurve: entweder mit
#            RocCurveDisplay.from_estimator(pipe, X_test, y_test) ODER mit
#            plt.plot(fpr, tpr) plus Diagonale. Schreibe die AUC in Titel/Label.
#
# Tipp: LogisticRegression aus sklearn.linear_model; StandardScaler aus
#       sklearn.preprocessing; Pipeline aus sklearn.pipeline (oder make_pipeline);
#       roc_auc_score, roc_curve und RocCurveDisplay aus sklearn.metrics.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")

# ab hier selbst schreiben ...
