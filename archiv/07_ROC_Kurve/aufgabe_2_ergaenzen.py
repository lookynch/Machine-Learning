# Übung 07 – ROC-Kurve | Aufgabe 2: Code ergänzen
# ===============================================
# Berechne die ROC-Kurve VON HAND. Modell und Scores sind vorgegeben.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

CSV_PATH = os.path.join(os.path.dirname(__file__), "roc_data.csv")


data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = Pipeline(steps=[("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=5000))])
clf.fit(X_train, y_train)
y_scores = clf.predict_proba(X_test)[:, 1]   # Wahrscheinlichkeit für Klasse 1

# ROC von Hand
# ============
P = np.sum(y_test == 1)   # Anzahl echter Positiver
N = np.sum(y_test == 0)   # Anzahl echter Negativer
thresholds = np.sort(np.unique(y_scores))[::-1]   # Schwellen absteigend

# TODO: für jeden Schwellenwert t in thresholds:
#   - Vorhersage bilden:  pred = y_scores >= t
#   - TP = Anzahl(pred UND y_test == 1),  FP = Anzahl(pred UND y_test == 0)
#   - TPR = TP / P  an tpr_list anhängen
#   - FPR = FP / N  an fpr_list anhängen
tpr_list = []
fpr_list = []

for t in thresholds:
    pred = y_scores >= t
    TP = np.sum(pred & (y_test == 1))
    FP = np.sum(pred & (y_test == 0))
    TPR = TP / P # Recall (True positiv + False negative)
    FPR = FP / N #
    tpr_list.append(TPR)
    fpr_list.append(FPR)





# # Vergleich mit sklearn
fpr_sk, tpr_sk, _ = roc_curve(y_test, y_scores)

# # Plot: eigene Kurve vs. sklearn
# # ==============================
plt.figure()
plt.plot(fpr_list, tpr_list, "-b", lw=2, label="ROC (von Hand)")
plt.plot(fpr_sk, tpr_sk, "--r", lw=1.5, label="ROC (sklearn)")
plt.plot([0, 1], [0, 1], ":k", label="Zufall")
plt.xlabel("Falsch-Positiv-Rate (FPR)")
plt.ylabel("Richtig-Positiv-Rate (TPR)")
plt.title("ROC-Kurve von Hand vs. sklearn")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
