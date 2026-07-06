# Übung 12 – K-Means Clustering | AUFGABE
# ============================================================
# Datensatz: blobs.csv
#   Spalte 0: x1                  ->  Merkmal 1
#   Spalte 1: x2                  ->  Merkmal 2
#   Spalte 2: label (wahres Cluster, nur zum Vergleich, NICHT fürs Clustering!)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Aufgabe a) Lies die Daten aus blobs.csv ein. Bilde X aus den ersten beiden
#            Spalten (Form (n, 2)). Die wahren Labels (letzte Spalte) werden
#            fürs Clustering NICHT verwendet (K-Means arbeitet unüberwacht).
# Aufgabe b) Fitte für k = 2..8 jeweils ein KMeans-Modell
#            (KMeans(n_clusters=k, n_init=10, random_state=0)). Sammle für
#            jedes k den Wert inertia_ (Trägheit) und den
#            silhouette_score(X, labels) (aus sklearn.metrics).
# Aufgabe c) Zeichne zwei Plots nebeneinander: (1) die Ellbogenkurve
#            (inertia_ über k) und (2) den Silhouettenwert über k.
# Aufgabe d) Bestimme das beste k als das k mit dem höchsten Silhouettenwert
#            (np.argmax) und gib es aus. Fitte damit erneut ein KMeans-Modell.
# Aufgabe e) Zeichne ein Streudiagramm der Punkte, eingefärbt nach den
#            K-Means-Labels (labels_). Zeichne zusätzlich die Cluster-Zentren
#            (cluster_centers_) als Marker ein (z.B. rotes X).
#
# Tipp: KMeans aus sklearn.cluster; silhouette_score aus sklearn.metrics.
#       Der Silhouettenwert liegt zwischen -1 und 1 (höher = besser getrennt).
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "blobs.csv")

# ab hier selbst schreiben ...
