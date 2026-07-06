# Übung 02 – Entscheidungsbaum | Aufgabe 3: Experiment
# ====================================================
# Wie wirkt sich die Baumtiefe auf Train- und Test-Accuracy aus (Overfitting)?
# Die Train-Accuracy ist vorgegeben. Ergänze die Test-Accuracy (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "breast_cancer.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

depths = np.arange(1, 15 + 1)
train_scores = []
test_scores = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=0)
    clf.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
    # TODO: Test-Accuracy berechnen und an test_scores anhängen

plt.figure()
plt.plot(depths, train_scores, "o-", label="Train")
plt.plot(depths, test_scores, "s-", label="Test")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Entscheidungsbaum – Overfitting bei wachsender Tiefe")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
