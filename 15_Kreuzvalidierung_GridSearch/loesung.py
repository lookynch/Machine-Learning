# Übung 15 – Kreuzvalidierung & GridSearch | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# Aufgabe a) Daten einlesen, X (alle außer letzter Spalte) und y (letzte, int)
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                # 13 Merkmale
y = data[:, -1].astype(int)     # Weinsorte (letzte Spalte)

# Aufgabe b) Train/Test-Split (test_size=0.3, random_state=0, stratify=y)
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Pipeline (StandardScaler + SVC) mit 5-facher Kreuzvalidierung
# --- LÖSUNG ---
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC()),
])
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5)
print(f"CV-Genauigkeit: {np.mean(cv_scores):.3f} +/- {np.std(cv_scores):.3f}")
print("Skalierung ist wichtig, weil die SVM auf Abständen beruht und Merkmale")
print("mit großen Wertebereichen sonst die Entscheidung dominieren würden.")

# Aufgabe d) GridSearchCV über C und gamma auf den Trainingsdaten
# --- LÖSUNG ---
param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
}
grid = GridSearchCV(pipe, param_grid, cv=5)
grid.fit(X_train, y_train)
print(f"\nbeste Parameter: {grid.best_params_}")
print(f"bester CV-Score: {grid.best_score_:.3f}")

# Aufgabe e) Bestes Modell auf Testdaten auswerten + optionaler Plot (CV über C)
# --- LÖSUNG ---
acc_test = accuracy_score(y_test, grid.best_estimator_.predict(X_test))
print(f"Test-Genauigkeit (bestes Modell): {acc_test:.3f}")

# Plot: mittlere CV-Genauigkeit je C (über die gamma-Werte gemittelt)
C_werte = param_grid["svc__C"]
mean_scores = grid.cv_results_["mean_test_score"]
param_C = np.array(grid.cv_results_["param_svc__C"], dtype=float)
mittel_je_C = [mean_scores[param_C == c].mean() for c in C_werte]

plt.figure(figsize=(8, 5))
plt.plot(C_werte, mittel_je_C, marker="o")
plt.xscale("log")
plt.xlabel("C (log-Skala)")
plt.ylabel("mittlere CV-Genauigkeit")
plt.title("GridSearch: CV-Genauigkeit in Abhängigkeit von C")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
