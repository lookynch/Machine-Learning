# Übung 04 – Logistische Regression | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay

CSV_PATH = os.path.join(os.path.dirname(__file__), "zwei_klassen.csv")

# Aufgabe a) Lies die Daten aus zwei_klassen.csv ein. Bilde X (die ersten beiden
#            Spalten, Form (n, 2)) und y (letzte Spalte als int, Form (n,)).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]                 # Merkmale x1, x2
y = data[:, -1].astype(int)     # Klassenlabel 0/1

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Baue eine Pipeline aus StandardScaler und LogisticRegression und
#            fitte sie auf den Trainingsdaten.
# --- LÖSUNG ---
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_train, y_train)

# Aufgabe d) Sag die Testdaten vorher und gib die Treffergenauigkeit
#            (accuracy_score) auf den Testdaten aus.
# --- LÖSUNG ---
y_pred = pipe.predict(X_test)
print(f"Treffergenauigkeit (Accuracy): {accuracy_score(y_test, y_pred):.3f}")

# Aufgabe e) Zeichne die Entscheidungsgrenze mit
#            DecisionBoundaryDisplay.from_estimator und lege die Testpunkte per
#            Scatter (nach Klasse gefärbt) darüber.
# --- LÖSUNG ---
fig, ax = plt.subplots(figsize=(7, 6))
DecisionBoundaryDisplay.from_estimator(
    pipe, X, alpha=0.3, ax=ax, response_method="predict",
    xlabel="x1", ylabel="x2",
)
scatter = ax.scatter(
    X_test[:, 0], X_test[:, 1], c=y_test, edgecolors="k", cmap="coolwarm"
)
ax.legend(*scatter.legend_elements(), title="Klasse")
ax.set_title("Logistische Regression – Entscheidungsgrenze (Testpunkte)")

plt.tight_layout()
plt.show()
