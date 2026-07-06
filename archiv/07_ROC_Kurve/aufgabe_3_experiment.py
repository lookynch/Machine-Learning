# Übung 07 – ROC-Kurve | Aufgabe 3: Experiment
# ============================================
# Vergleiche die ROC-Kurven mehrerer Klassifikatoren in einem Plot.
# Ergänze die Score-Berechnung pro Modell (TODO).

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, roc_auc_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "roc_data.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

models = {
    "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000))]),
    "KNN (k=7)": Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=7))]),
    "Entscheidungsbaum": DecisionTreeClassifier(max_depth=3, random_state=0),
}

plt.figure()
for name, model in models.items():
    model.fit(X_train, y_train)
    # TODO: Wahrscheinlichkeit für Klasse 1 berechnen:
    #       y_scores = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    auc = roc_auc_score(y_test, y_scores)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], "--k", label="Zufall")
plt.xlabel("Falsch-Positiv-Rate (FPR)")
plt.ylabel("Richtig-Positiv-Rate (TPR)")
plt.title("ROC-Vergleich mehrerer Klassifikatoren")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
