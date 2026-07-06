# Übung 06 – ROC und AUC | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, RocCurveDisplay

CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")

# Aufgabe a) Lies die Daten aus brustkrebs.csv ein. Bilde X (alle Spalten außer
#            der letzten, Form (n, 30)) und y (letzte Spalte als int, Form (n,)).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                # 30 Merkmale
y = data[:, -1].astype(int)     # 0 = bösartig, 1 = gutartig

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Baue eine Pipeline aus StandardScaler und
#            LogisticRegression(max_iter=5000) und fitte sie auf den
#            Trainingsdaten.
# --- LÖSUNG ---
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
pipe.fit(X_train, y_train)

# Aufgabe d) Hole die Wahrscheinlichkeiten der positiven Klasse mit
#            predict_proba(X_test)[:, 1]. Gib die AUC mit
#            roc_auc_score(y_test, y_score) aus und berechne zusätzlich
#            fpr, tpr, thresholds = roc_curve(y_test, y_score).
# --- LÖSUNG ---
y_score = pipe.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_score)
print(f"AUC: {auc:.3f}")
fpr, tpr, thresholds = roc_curve(y_test, y_score)
print(f"Anzahl Schwellenwerte (thresholds): {len(thresholds)}")

# Aufgabe e) Zeichne die ROC-Kurve: entweder mit
#            RocCurveDisplay.from_estimator(pipe, X_test, y_test) ODER mit
#            plt.plot(fpr, tpr) plus Diagonale. Schreibe die AUC in Titel/Label.
# --- LÖSUNG ---
fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name="Logistische Regression")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Zufall")
ax.set_xlabel("Falsch-Positiv-Rate (FPR)")
ax.set_ylabel("Richtig-Positiv-Rate (TPR)")
ax.set_title(f"ROC-Kurve (AUC = {auc:.3f})")
ax.legend()

plt.tight_layout()
plt.show()
