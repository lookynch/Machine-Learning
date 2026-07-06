# Übung 08 – Entscheidungsbaum (Regression) | AUFGABE
# ============================================================
# Datensatz: diabetes.csv (10 Merkmale; Ziel "target" (Krankheitsverlauf)
#            in der letzten Spalte)
# Einlesen IMMER mit np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1).
# Erlaubt sind NUR numpy, matplotlib und sklearn (KEIN pandas).
# Modelle mit sklearn fitten; Auswertung/Plots mit fertigen Funktionen.
#
# Aufgabe a) Lies die Daten aus diabetes.csv ein. Bilde X (alle Spalten außer
#            der letzten) und y (letzte Spalte als float).
# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# Aufgabe c) Fitte einen DecisionTreeRegressor(max_depth=4, random_state=0).
#            Gib auf den Testdaten R^2 (r2_score), MAE (mean_absolute_error)
#            und RMSE (np.sqrt(mean_squared_error)) aus.
# Aufgabe d) Probiere max_depth von 1 bis 12 durch. Sammle jeweils Train- und
#            Test-R^2 und plotte beide Kurven über die Tiefe. Zeige damit die
#            Überanpassung bei großer Tiefe (Train-R^2 -> 1, Test-R^2 fällt).
# Aufgabe e) Plot "wahr vs. vorhergesagt": Streudiagramm von y_test (x-Achse)
#            gegen y_pred (y-Achse) plus eine Diagonale als Referenz
#            (plt.plot mit min/max der wahren Werte).
#
# Tipp: DecisionTreeRegressor aus sklearn.tree; r2_score, mean_absolute_error
#       und mean_squared_error aus sklearn.metrics; RMSE = np.sqrt(MSE).
# ============================================================
import os
import numpy as np

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")

# ab hier selbst schreiben ...
