# Übung 09 – Random Forest | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "brustkrebs.csv")

# Aufgabe a) Lies die Daten aus brustkrebs.csv ein. Bilde X (alle Spalten außer
#            der letzten) und y (letzte Spalte als int). Lies zusätzlich die
#            Feature-Namen aus der Kopfzeile ein (ohne die letzte Spalte
#            "target"). Tipp: np.genfromtxt(..., dtype=str, max_rows=1).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                 # 30 Merkmale
y = data[:, -1].astype(int)     # Diagnose 0/1

kopfzeile = np.genfromtxt(CSV_PATH, delimiter=",", dtype=str, max_rows=1)
feature_names = kopfzeile[:-1]  # ohne "target"
print(f"Datenform: X={X.shape}, Klassen={np.unique(y)}")
print(f"Anzahl Merkmale: {len(feature_names)}")

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Fitte einen einzelnen DecisionTreeClassifier(random_state=0) und
#            einen RandomForestClassifier(n_estimators=200, random_state=0).
#            Gib für beide die Test-Accuracy (accuracy_score) aus und vergleiche.
# --- LÖSUNG ---
baum = DecisionTreeClassifier(random_state=0)
baum.fit(X_train, y_train)
acc_baum = accuracy_score(y_test, baum.predict(X_test))

wald = RandomForestClassifier(n_estimators=200, random_state=0)
wald.fit(X_train, y_train)
acc_wald = accuracy_score(y_test, wald.predict(X_test))

print("\nVergleich der Test-Accuracy:")
print(f"  Einzelner Entscheidungsbaum: {acc_baum:.3f}")
print(f"  Random Forest (200 Bäume):   {acc_wald:.3f}")

# Aufgabe d) Hole die feature_importances_ des Random Forest. Bestimme mit
#            np.argsort die 10 wichtigsten Merkmale und plotte sie als
#            horizontales Balkendiagramm (plt.barh) mit den Feature-Namen.
# --- LÖSUNG ---
importances = wald.feature_importances_
top10 = np.argsort(importances)[-10:]   # aufsteigend -> die 10 wichtigsten am Ende

plt.figure(figsize=(9, 6))
plt.barh(feature_names[top10], importances[top10], color="teal")
plt.xlabel("Wichtigkeit (feature_importances_)")
plt.title("Random Forest: die 10 wichtigsten Merkmale")
plt.tight_layout()

# Aufgabe e) Gib ein Kurzfazit als print aus: Der Random Forest ist meist etwas
#            besser bzw. robuster als ein einzelner Entscheidungsbaum.
# --- LÖSUNG ---
print("\nFazit:")
print("  Der Random Forest mittelt über viele Bäume und ist dadurch meist")
print("  etwas genauer und deutlich robuster (weniger Überanpassung) als ein")
print("  einzelner Entscheidungsbaum.")

plt.show()
