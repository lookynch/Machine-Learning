# Übung 07 – Entscheidungsbaum (Klassifikation) | AUFGABE
# ============================================================
# Datensatz: wein.csv (13 chemische Merkmale; Ziel "target" (Rebsorte 0/1/2)
#            in der letzten Spalte)
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X (alle Spalten außer der
#            letzten) und y (letzte Spalte als int).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# Aufgabe c) Fitte einen DecisionTreeClassifier(random_state=0) OHNE
#            Tiefenbegrenzung. Gib die Accuracy (accuracy_score) auf Trainings-
#            UND Testdaten aus. Beobachte die Überanpassung (Train ~ 1.0, Test
#            deutlich niedriger).
# Aufgabe d) Probiere max_depth von 1 bis 10 durch. Sammle jeweils Train- und
#            Test-Accuracy und plotte beide Kurven über die Tiefe. Bestimme das
#            beste max_depth (np.argmax der Test-Accuracy) und gib es aus.
# Aufgabe e) Fitte einen flachen Baum DecisionTreeClassifier(max_depth=3,
#            random_state=0) und visualisiere ihn mit plot_tree (filled=True,
#            feature_names optional).
#
# Tipp: DecisionTreeClassifier und plot_tree aus sklearn.tree; accuracy_score
#       aus sklearn.metrics; für die Feature-Namen genügen generische Namen.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# ab hier selbst schreiben ...
