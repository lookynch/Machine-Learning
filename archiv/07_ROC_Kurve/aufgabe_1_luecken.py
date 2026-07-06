# Übung 07 – ROC-Kurve | Aufgabe 1: Lücken füllen
# ===============================================
# Ersetze jedes ? durch eine sinnvolle Variable oder einen sinnvollen Wert.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

# Daten aus CSV laden (Breast Cancer: 30 Merkmale + target in der letzten Spalte)
# ===============================================================================
CSV_PATH = os.path.join(os.path.dirname(__file__), "roc_data.csv")


data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]
y = data[:, -1].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

# Modell trainieren
# =================
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(max_iter=5000)),
])
clf.fit(X_train, y_train)

# Wahrscheinlichkeiten für die POSITIVE Klasse (Klasse 1)
# =======================================================
# predict_proba liefert je Zeile [P(Klasse 0), P(Klasse 1)]
y_scores = clf.predict_proba(X_test)[:, -1]   # ? -> Spaltenindex der positiven Klasse

# ROC-Kurve und AUC berechnen
# ===========================
fpr, tpr, thresholds = roc_curve(y_test, y_scores)   # ? -> wahre Testlabels, Scores
auc = roc_auc_score(y_test, y_scores)                # ? -> wahre Testlabels, Scores
print(f"AUC: {auc:.3f}")

# Plot
# ====
plt.figure()
plt.plot(fpr, tpr, "-b", lw=2, label=f"ROC (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "--k", label="Zufall")   # Diagonale = zufälliges Raten
plt.xlabel("Falsch-Positiv-Rate (FPR)")
plt.ylabel("Richtig-Positiv-Rate (TPR)")
plt.title("ROC-Kurve – Logistische Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
