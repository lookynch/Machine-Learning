# Übung 04 – Regression | Aufgabe 3: Experiment
# =============================================
# Wie hängt die Anpassungsgüte vom Polynomgrad ab (Bias/Varianz)?
# Die Train-SSR ist vorgegeben. Ergänze die Test-SSR (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

CSV_PATH = os.path.join(os.path.dirname(__file__), "data_regression.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X_loaded = data[:, 1:2]
Y_loaded = data[:, 2:3]

degrees = list(range(1, 8 + 1))
train_ssr = []
test_ssr = []

for d in degrees:
    poly = PolynomialFeatures(degree=d, include_bias=True)
    X = poly.fit_transform(X_loaded)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y_loaded, train_size=0.8, random_state=28
    )
    model = LinearRegression(fit_intercept=False).fit(X_train, Y_train)
    train_ssr.append(float(np.sum((Y_train - model.predict(X_train)) ** 2)))
    # TODO: Test-SSR berechnen und an test_ssr anhängen (analog zur Train-SSR)

plt.figure()
plt.plot(degrees, train_ssr, "o-", label="Train-SSR")
plt.plot(degrees, test_ssr, "s-", label="Test-SSR")
plt.xlabel("Polynomgrad")
plt.ylabel("SSR")
plt.title("Regression – SSR über den Polynomgrad")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
