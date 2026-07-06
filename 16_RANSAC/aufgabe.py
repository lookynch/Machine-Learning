# Übung 16 – RANSAC | AUFGABE
# ============================================================
# Datensatz: ausreisser.csv
#   Spalte 0: x   ->  Merkmal X
#   Spalte 1: y   ->  Ziel y  (letzte Spalte)
#
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Das Modell wird mit sklearn gefittet; für Auswertung/Plots die fertigen
# Funktionen von sklearn/numpy/matplotlib nutzen (nichts von Hand rechnen).
#
# Ziel: Die Daten folgen einem linearen Zusammenhang (wahre Steigung 1.1),
#       enthalten aber kräftige Ausreißer. Vergleiche eine gewöhnliche
#       LinearRegression mit dem robusten RANSACRegressor.
#
# Aufgabe a) Lies die Daten aus ausreisser.csv ein. Bilde X (Form (n, 1))
#            und y (Form (n,)).
# Aufgabe b) Fitte eine LinearRegression auf ALLEN Daten. Fitte außerdem einen
#            RANSACRegressor(random_state=0) auf allen Daten.
# Aufgabe c) Gib die Koeffizienten beider Modelle aus. Für RANSAC über
#            ransac.estimator_.coef_[0] und ransac.estimator_.intercept_, für
#            die lineare Regression über lin.coef_[0] und lin.intercept_.
#            Beobachte: Welches Modell liegt näher an der wahren Steigung 1.1?
# Aufgabe d) Hol dir die Inlier-Maske über ransac.inlier_mask_ (die Outlier
#            sind ~ dieser Maske). Zeichne ein Streudiagramm, in dem Inlier und
#            Outlier unterschiedlich eingefärbt sind.
# Aufgabe e) Zeichne beide Regressionsgeraden über np.linspace in dasselbe
#            Diagramm (LinearRegression vs. RANSAC) und ergänze eine Legende.
#
# Tipp: LinearRegression und RANSACRegressor aus sklearn.linear_model;
#       X mit reshape(-1, 1) in Form (n, 1) bringen; die Inlier-Maske ist ein
#       boolesches Array, ~maske liefert die Outlier.
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "ausreisser.csv")

# ab hier selbst schreiben ...
