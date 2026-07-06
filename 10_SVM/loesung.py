# Übung 10 – Support Vector Machine (SVM) | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay

CSV_PATH = os.path.join(os.path.dirname(__file__), "monde.csv")

# Aufgabe a) Daten einlesen, X (n, 2) und y (n,) als int bilden
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :2]                 # zwei Merkmale
y = data[:, -1].astype(int)     # Klassenlabel (letzte Spalte)

# Aufgabe b) Train/Test-Split (test_size=0.3, random_state=0, stratify=y)
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Lineare und RBF-SVM fitten, Test-Genauigkeit vergleichen
# --- LÖSUNG ---
svm_linear = SVC(kernel="linear")
svm_linear.fit(X_train, y_train)
acc_linear = accuracy_score(y_test, svm_linear.predict(X_test))

svm_rbf = SVC(kernel="rbf", gamma="scale")
svm_rbf.fit(X_train, y_train)
acc_rbf = accuracy_score(y_test, svm_rbf.predict(X_test))

print(f"Test-Genauigkeit linear: {acc_linear:.3f}")
print(f"Test-Genauigkeit rbf:    {acc_rbf:.3f}")
print("-> Die RBF-SVM ist deutlich besser, da die Monde nicht linear trennbar sind.")

# Aufgabe d) Entscheidungsgrenzen beider Modelle in zwei Subplots plotten
# --- LÖSUNG ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, modell, titel in [(ax1, svm_linear, "linear"), (ax2, svm_rbf, "rbf")]:
    DecisionBoundaryDisplay.from_estimator(
        modell, X, ax=ax, alpha=0.3, cmap="coolwarm", response_method="predict"
    )
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=25)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"SVM (Kernel: {titel})")
plt.tight_layout()

# Aufgabe e) RBF-SVM: gamma variieren, Test-Genauigkeit ausgeben, Leitfrage
# --- LÖSUNG ---
print("\ngamma-Variation (RBF-Kernel):")
for gamma in [0.1, 1, 30]:
    modell = SVC(kernel="rbf", gamma=gamma)
    modell.fit(X_train, y_train)
    acc = accuracy_score(y_test, modell.predict(X_test))
    print(f"  gamma={gamma:>4}: Test-Genauigkeit = {acc:.3f}")
print("Leitfrage: Kleines gamma glättet die Grenze stark (Gefahr der Unteranpassung),")
print("           großes gamma passt sich einzelnen Punkten an (Gefahr der Überanpassung).")

plt.show()
