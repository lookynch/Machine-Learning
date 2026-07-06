# Übung 02 – Entscheidungsbaum | Aufgabe 2: Code ergänzen
# =======================================================
# Regression auf dem Diabetes-Datensatz. Ergänze die mit TODO markierten Stellen.

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score as cvscore

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")



data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1,)
X = data[:, :-1]     # alle Merkmalsspalten
y = data[:, -1]      # Zielwert (kontinuierlich)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# a) Regressionsbaum
# ==================
# TODO: DecisionTreeRegressor(max_depth=4, random_state=0) erstellen und trainieren
# for i in range(1, 20):
    # tree = DecisionTreeRegressor(max_depth=i, random_state=0)
    # tree.fit(X_train, y_train)
    # y_pred_tree = tree.predict(X_train)
    # ergebnis = mean_squared_error(y_train, y_pred_tree)
    # r2_score_var = r2_score(y_train, y_pred_tree)
    # print(i, ergebnis, r2_score_var)
    
tree = DecisionTreeRegressor(max_depth=2, random_state=0)
crossvalidation = cvscore(tree, X, y, cv=5, scoring="neg_mean_squared_error")
print(np.mean(crossvalidation))
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_train)
ergebnis = mean_squared_error(y_train, y_pred_tree)
r2_score_var = r2_score(y_train, y_pred_tree)

# # TODO: Vorhersage y_pred_tree auf den Testdaten berechnen
# y_pred_tree = tree.predict(X_test)

# # b) Vergleichsmodell: lineare Regression
# # =======================================
# # TODO: LinearRegression erstellen, trainieren und y_pred_lin berechnen
# y_pred_lin = None

# # c) Auswertung
# # =============
# # TODO: für beide Modelle MSE und R2 berechnen und ausgeben
# # Hinweis: mean_squared_error(y_test, ...) und r2_score(y_test, ...)
# print("Regressionsbaum : MSE = ..., R2 = ...")
# print("Lineare Regr.   : MSE = ..., R2 = ...")
