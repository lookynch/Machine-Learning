# Übung 14 – PCA (Hauptkomponentenanalyse) | LÖSUNG
# ============================================================
# Modelle nur mit sklearn gefittet; Auswertung/Plots mit fertigen Funktionen.
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

CSV_PATH = os.path.join(os.path.dirname(__file__), "wein.csv")

# Aufgabe a) Daten einlesen. X aus allen Spalten außer der letzten, y aus der
#            letzten Spalte (als int, nur zum Einfärben).
# --- LÖSUNG ---
data = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
X = data[:, :-1]                # 13 Merkmale
y = data[:, -1].astype(int)     # Weinklasse 0/1/2

# Aufgabe b) X mit StandardScaler standardisieren.
# --- LÖSUNG ---
scaler = StandardScaler()
X_std = scaler.fit_transform(X)

# Aufgabe c) PCA() (alle Komponenten) fitten; explained_variance_ratio_ und
#            dessen kumulierte Summe ausgeben; Anzahl Komponenten für >= 90 %
#            Varianz bestimmen.
# --- LÖSUNG ---
pca = PCA()
pca.fit(X_std)
evr = pca.explained_variance_ratio_
cumsum = np.cumsum(evr)
print("Erklärte Varianz je Komponente:")
for i, (v, c) in enumerate(zip(evr, cumsum), start=1):
    print(f"  PC{i:2d}: {v:.3f}   kumuliert: {c:.3f}")
n_90 = int(np.argmax(cumsum >= 0.9)) + 1
print(f"\nKomponenten für >= 90 % erklärte Varianz: {n_90}")

# Aufgabe d) Scree-Plot: erklärte Varianz je Komponente als Balken plus
#            kumulierte Kurve.
# --- LÖSUNG ---
komponenten = np.arange(1, len(evr) + 1)
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(komponenten, evr, alpha=0.7, label="erklärte Varianz je PC")
ax.plot(komponenten, cumsum, marker="o", color="red",
        label="kumulierte erklärte Varianz")
ax.axhline(0.9, color="gray", linestyle="--", label="90 %-Schwelle")
ax.set_xlabel("Hauptkomponente")
ax.set_ylabel("Anteil erklärte Varianz")
ax.set_title("Scree-Plot")
ax.set_xticks(komponenten)
ax.legend()

plt.tight_layout()

# Aufgabe e) Mit PCA(n_components=2) auf 2D projizieren und als Streudiagramm
#            plotten, eingefärbt nach der Weinklasse y.
# --- LÖSUNG ---
pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_std)
fig2, ax2 = plt.subplots(figsize=(7, 6))
streu = ax2.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="viridis", alpha=0.8)
ax2.set_xlabel("Hauptkomponente 1")
ax2.set_ylabel("Hauptkomponente 2")
ax2.set_title("Wein-Daten in 2D (PCA-Projektion)")
legende = ax2.legend(*streu.legend_elements(), title="Weinklasse")
ax2.add_artist(legende)

plt.tight_layout()
plt.show()
