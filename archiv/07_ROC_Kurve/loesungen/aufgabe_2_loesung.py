# Übung 07 – ROC-Kurve | Aufgabe 2: LÖSUNG (ROC von Hand)
# =======================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "roc_data.csv")
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = Pipeline(steps=[("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=5000))])
clf.fit(X_train, y_train)
y_scores = clf.predict_proba(X_test)[:, 1]

# ROC von Hand
P = np.sum(y_test == 1)
N = np.sum(y_test == 0)
thresholds = np.sort(np.unique(y_scores))[::-1]

tpr_list = [0.0]   # Startpunkt (0, 0): nichts als positiv vorhergesagt
fpr_list = [0.0]
for t in thresholds:
    pred = y_scores >= t
    tp = np.sum(pred & (y_test == 1))
    fp = np.sum(pred & (y_test == 0))
    tpr_list.append(tp / P)
    fpr_list.append(fp / N)

# Fläche unter der eigenen Kurve (Trapezregel) ~ AUC
fpr_arr = np.array(fpr_list)
tpr_arr = np.array(tpr_list)
auc_manuell = np.sum(np.diff(fpr_arr) * (tpr_arr[1:] + tpr_arr[:-1]) / 2)
print(f"AUC (von Hand, Trapezregel): {auc_manuell:.3f}")

fpr_sk, tpr_sk, _ = roc_curve(y_test, y_scores)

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
