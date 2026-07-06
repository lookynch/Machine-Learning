# Übung 14 – PCA (Hauptkomponentenanalyse) | AUFGABE
# ============================================================
# Datensatz: wein.csv
#   Spalten 0..12: 13 chemische Merkmale eines Weins
#   letzte Spalte: target (Weinklasse 0/1/2, nur zum Einfärben)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X aus allen Spalten außer
#            der letzten (Form (n, 13)) und y aus der letzten Spalte (als int,
#            nur zum Einfärben).
# Aufgabe b) Standardisiere X mit StandardScaler (fit_transform). Das ist bei
#            PCA wichtig, weil die Merkmale sehr unterschiedliche Skalen haben.
# Aufgabe c) Fitte eine PCA() (alle Komponenten) auf den standardisierten Daten.
#            Gib explained_variance_ratio_ und dessen kumulierte Summe
#            (np.cumsum) aus. Gib außerdem aus, wie viele Komponenten für
#            >= 90 % erklärte Varianz nötig sind (np.argmax(cumsum >= 0.9) + 1).
# Aufgabe d) Zeichne einen Scree-Plot: erklärte Varianz je Komponente als
#            Balken plus die kumulierte Varianz als Kurve.
# Aufgabe e) Projiziere die Daten mit PCA(n_components=2) auf 2D
#            (fit_transform) und zeichne ein Streudiagramm der beiden ersten
#            Hauptkomponenten, eingefärbt nach der Weinklasse y.
#
# Tipp: PCA aus sklearn.decomposition; StandardScaler aus
#       sklearn.preprocessing. Ohne Standardisierung würden Merkmale mit großen
#       Zahlenwerten die Hauptkomponenten dominieren.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# ab hier selbst schreiben ...
