# Übung 13 – Gaussian Mixture | AUFGABE
# ============================================================
# Datensatz: cluster_daten.csv
#   Spalte 0: x1                  ->  Merkmal 1
#   Spalte 1: x2                  ->  Merkmal 2
#   Spalte 2: label (wahres Cluster 0/1/2, für den Gütevergleich)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Die drei Cluster haben unterschiedliche, teils schräge Formen. Ein Gaussian
# Mixture Model (GMM) kann solche Cluster besser beschreiben als K-Means.
#
# Aufgabe a) Lies die Daten aus cluster_daten.csv ein. Bilde X aus den ersten
#            beiden Spalten (Form (n, 2)) und y_true aus der letzten Spalte
#            (als int).
# Aufgabe b) Fitte ein GaussianMixture(n_components=3, random_state=0) auf X
#            und weise mit predict(X) jedem Punkt ein Cluster zu (labels).
# Aufgabe c) Gib die Clustergüte aus: adjusted_rand_score(y_true, labels)
#            (nutzt die wahren Labels) UND silhouette_score(X, labels)
#            (ohne wahre Labels). Beide aus sklearn.metrics.
# Aufgabe d) Zeichne ein Streudiagramm der Punkte, eingefärbt nach den
#            GMM-Labels.
# Aufgabe e) Fitte zum Vergleich KMeans(n_clusters=3, n_init=10, random_state=0)
#            auf X, gib dessen adjusted_rand_score aus und vergleiche mit dem
#            GMM-Wert (kurzes Fazit als print).
#
# Tipp: GaussianMixture aus sklearn.mixture; KMeans aus sklearn.cluster;
#       adjusted_rand_score & silhouette_score aus sklearn.metrics.
#       Der Adjusted-Rand-Score liegt zwischen ~0 (zufällig) und 1 (perfekt).
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "cluster_daten.csv")

# ab hier selbst schreiben ...
