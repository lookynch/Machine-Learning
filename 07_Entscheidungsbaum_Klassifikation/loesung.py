# Übung 07 – Entscheidungsbaum (Klassifikation) | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# Aufgabe a) Lies die Daten aus wein.csv ein. Bilde X (alle Spalten außer der
#            letzten) und y (letzte Spalte als int).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                 # 13 Merkmale
y = data[:, -1].astype(int)     # Rebsorte 0/1/2
print(f"Datenform: X={X.shape}, Klassen={np.unique(y)}")

# Aufgabe b) Teile mit train_test_split in Trainings- und Testdaten
#            (test_size=0.3, random_state=0, stratify=y).
# --- LÖSUNG ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y
)

# Aufgabe c) Fitte einen DecisionTreeClassifier(random_state=0) OHNE
#            Tiefenbegrenzung. Gib die Accuracy (accuracy_score) auf Trainings-
#            UND Testdaten aus. Beobachte die Überanpassung (Train ~ 1.0, Test
#            deutlich niedriger).
# --- LÖSUNG ---
baum = DecisionTreeClassifier(random_state=0)
baum.fit(X_train, y_train)
acc_train = accuracy_score(y_train, baum.predict(X_train))
acc_test = accuracy_score(y_test, baum.predict(X_test))
print("\nBaum ohne Tiefenbegrenzung:")
print(f"  Train-Accuracy: {acc_train:.3f}")
print(f"  Test-Accuracy:  {acc_test:.3f}")
print("  -> Train ~ 1.0 deutet auf Überanpassung hin.")

# Aufgabe d) Probiere max_depth von 1 bis 10 durch. Sammle jeweils Train- und
#            Test-Accuracy und plotte beide Kurven über die Tiefe. Bestimme das
#            beste max_depth (np.argmax der Test-Accuracy) und gib es aus.
# --- LÖSUNG ---
tiefen = np.arange(1, 11)
train_acc = []
test_acc = []
for d in tiefen:
    m = DecisionTreeClassifier(max_depth=d, random_state=0)
    m.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, m.predict(X_train)))
    test_acc.append(accuracy_score(y_test, m.predict(X_test)))
train_acc = np.array(train_acc)
test_acc = np.array(test_acc)

bestes_depth = tiefen[np.argmax(test_acc)]
print(f"\nBestes max_depth (nach Test-Accuracy): {bestes_depth} "
      f"(Test-Accuracy {test_acc.max():.3f})")

plt.figure(figsize=(7, 5))
plt.plot(tiefen, train_acc, marker="o", label="Train-Accuracy")
plt.plot(tiefen, test_acc, marker="s", label="Test-Accuracy")
plt.axvline(bestes_depth, color="gray", linestyle="--",
            label=f"bestes max_depth = {bestes_depth}")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Entscheidungsbaum: Accuracy über die Baumtiefe")
plt.legend()

# Aufgabe e) Fitte einen flachen Baum DecisionTreeClassifier(max_depth=3,
#            random_state=0) und visualisiere ihn mit plot_tree (filled=True,
#            feature_names optional).
# --- LÖSUNG ---
flach = DecisionTreeClassifier(max_depth=3, random_state=0)
flach.fit(X_train, y_train)
feature_names = [f"Merkmal {i}" for i in range(X.shape[1])]

plt.figure(figsize=(14, 8))
plot_tree(flach, filled=True, feature_names=feature_names,
          class_names=["Sorte 0", "Sorte 1", "Sorte 2"], rounded=True)
plt.title("Entscheidungsbaum (max_depth=3)")

plt.tight_layout()
plt.show()
