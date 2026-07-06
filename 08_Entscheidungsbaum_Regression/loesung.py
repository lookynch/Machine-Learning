# Übung 08 – Entscheidungsbaum (Regression) | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

CSV_PATH = os.path.join(os.path.dirname(__file__), "diabetes.csv")

# Aufgabe a) Lies die Daten aus diabetes.csv ein. Bilde X (alle Spalten außer
#            der letzten) und y (letzte Spalte als float).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                 # 10 Merkmale
y = data[:, -1].astype(float)   # Krankheitsverlauf
print(f"Datenform: X={X.shape}, y-Bereich=[{y.min():.1f}, {y.max():.1f}]")

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)

# Aufgabe c) Fitte einen DecisionTreeRegressor(max_depth=4, random_state=0).
#            Gib auf den Testdaten R^2 (r2_score), MAE (mean_absolute_error)
#            und RMSE (np.sqrt(mean_squared_error)) aus.
# --- LÖSUNG ---
modell = DecisionTreeRegressor(max_depth=4, random_state=0)
modell.fit(X_train, y_train)
y_pred = modell.predict(X_test)
print("\nDecisionTreeRegressor (max_depth=4) auf Testdaten:")
print(f"  R^2:  {r2_score(y_test, y_pred):.3f}")
print(f"  MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

# Aufgabe d) Probiere max_depth von 1 bis 12 durch. Sammle jeweils Train- und
#            Test-R^2 und plotte beide Kurven über die Tiefe. Zeige damit die
#            Überanpassung bei großer Tiefe (Train-R^2 -> 1, Test-R^2 fällt).
# --- LÖSUNG ---
tiefen = np.arange(1, 13)
train_r2 = []
test_r2 = []
for d in tiefen:
    m = DecisionTreeRegressor(max_depth=d, random_state=0)
    m.fit(X_train, y_train)
    train_r2.append(r2_score(y_train, m.predict(X_train)))
    test_r2.append(r2_score(y_test, m.predict(X_test)))
train_r2 = np.array(train_r2)
test_r2 = np.array(test_r2)

bestes_depth = tiefen[np.argmax(test_r2)]
print(f"\nBestes max_depth (nach Test-R^2): {bestes_depth} "
      f"(Test-R^2 {test_r2.max():.3f})")

plt.figure(figsize=(7, 5))
plt.plot(tiefen, train_r2, marker="o", label="Train-R^2")
plt.plot(tiefen, test_r2, marker="s", label="Test-R^2")
plt.xlabel("max_depth")
plt.ylabel("R^2")
plt.title("Regressionsbaum: R^2 über die Baumtiefe (Überanpassung)")
plt.legend()

# Aufgabe e) Plot "wahr vs. vorhergesagt": Streudiagramm von y_test (x-Achse)
#            gegen y_pred (y-Achse) plus eine Diagonale als Referenz
#            (plt.plot mit min/max der wahren Werte).
# --- LÖSUNG ---
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.7, label="Testpunkte")
grenzen = [y_test.min(), y_test.max()]
plt.plot(grenzen, grenzen, color="red", linestyle="--", label="ideal (y = x)")
plt.xlabel("wahrer Wert")
plt.ylabel("vorhergesagter Wert")
plt.title("Wahr vs. vorhergesagt (max_depth=4)")
plt.legend()

plt.tight_layout()
plt.show()
