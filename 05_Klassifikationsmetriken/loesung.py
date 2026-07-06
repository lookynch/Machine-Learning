# Übung 05 – Klassifikationsmetriken | LÖSUNG
# ============================================================
# Modell nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X (alle Spalten außer der
#            letzten, Form (n, 13)) und y (letzte Spalte als int, Form (n,)).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                # 13 Merkmale
y = data[:, -1].astype(int)     # Weinsorte 0/1/2

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Baue eine Pipeline aus StandardScaler und
#            LogisticRegression(max_iter=5000), fitte sie auf den Trainingsdaten
#            und sag die Testdaten vorher.
# --- LÖSUNG ---
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

# Aufgabe d) Gib die Treffergenauigkeit (accuracy_score) aus UND gib den
#            classification_report(y_test, y_pred) aus (Precision/Recall/F1).
# --- LÖSUNG ---
print(f"Treffergenauigkeit (Accuracy): {accuracy_score(y_test, y_pred):.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Aufgabe e) Berechne die Konfusionsmatrix mit confusion_matrix und stelle sie
#            mit ConfusionMatrixDisplay grafisch dar.
# --- LÖSUNG ---
cm = confusion_matrix(y_test, y_pred)
print("Konfusionsmatrix:")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
disp.ax_.set_title("Konfusionsmatrix – Weinsorten")

plt.tight_layout()
plt.show()
