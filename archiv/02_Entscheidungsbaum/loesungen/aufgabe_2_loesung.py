# Übung 02 – Entscheidungsbaum | Aufgabe 2: LÖSUNG
# ================================================

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "diabetes.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# a) Regressionsbaum
tree = DecisionTreeRegressor(max_depth=4, random_state=0)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

# b) Vergleichsmodell: lineare Regression
lin = LinearRegression()
lin.fit(X_train, y_train)
y_pred_lin = lin.predict(X_test)

# c) Auswertung
mse_tree = mean_squared_error(y_test, y_pred_tree)
r2_tree = r2_score(y_test, y_pred_tree)
mse_lin = mean_squared_error(y_test, y_pred_lin)
r2_lin = r2_score(y_test, y_pred_lin)

print(f"Regressionsbaum : MSE = {mse_tree:8.1f}, R2 = {r2_tree:.3f}")
print(f"Lineare Regr.   : MSE = {mse_lin:8.1f}, R2 = {r2_lin:.3f}")
