# Übung 07 – ROC-Kurve | Aufgabe 1: LÖSUNG
# =========================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "roc_data.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(max_iter=5000)),
])
clf.fit(X_train, y_train)

# Spalte 1 = Wahrscheinlichkeit für die positive Klasse (Klasse 1)
y_scores = clf.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_scores)
auc = roc_auc_score(y_test, y_scores)
print(f"AUC: {auc:.3f}")

plt.figure()
plt.plot(fpr, tpr, "-b", lw=2, label=f"ROC (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "--k", label="Zufall")
plt.xlabel("Falsch-Positiv-Rate (FPR)")
plt.ylabel("Richtig-Positiv-Rate (TPR)")
plt.title("ROC-Kurve – Logistische Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
