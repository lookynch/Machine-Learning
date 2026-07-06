# 06 – Clustering: Gaussian Mixture Model (GMM) mit EM

Selbst implementiertes **Gaussian Mixture Model**, trainiert mit dem
**EM-Algorithmus** (Expectation-Maximization) auf 2D-Daten.
Daten: **4 echte Cluster** à 120 Punkte (Streuung `spread = 0.7`), gespeichert in
**`clusters.csv`** (Spalten `feature1, feature2, label`) und gelesen mit
`numpy.genfromtxt`. (CSV neu erzeugen: `python daten_erzeugen.py`.)

Der EM-Algorithmus wechselt zwischen:
- **E-Step** (Expectation): Für jeden Punkt die Zuständigkeit (responsibility) zu jedem
  Cluster berechnen – proportional zu `π_k · N(x | μ_k, σ_k²)`, danach normalisieren.
- **M-Step** (Maximization): Cluster-Zentren `μ_k`, Varianzen `σ_k²` und Mischungs-
  gewichte `π_k` als (mit den responsibilities) gewichtete Mittel neu berechnen.

## Aufgabe 1 – `aufgabe_1_ergaenzen.py` (Code ergänzen)
Der M-Step ist vorgegeben. Ergänze den **E-Step** (`# TODO`): Distanzen, responsibilities,
Normalisierung und `predictions = argmax(...)`.

## Aufgabe 2 – `aufgabe_2_luecken.py` (Lücken füllen)
Der E-Step ist vorgegeben. Ersetze die `?` im **M-Step** (Nenner der Center-Aktualisierung,
Varianz, Mischungsgewichte).

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Für verschiedene Cluster-Anzahlen `n = 2..15` werden **Silhouette-Score** und
**Adjusted Rand Index (ARI)** berechnet und geplottet.
- Ergänze das Anhängen des Silhouette-Scores (`# TODO`).

**Leitfragen:** Bei welcher Cluster-Anzahl sind beide Metriken am besten? Findet das
Verfahren die wahre Anzahl (4) wieder? Wie verhalten sich Silhouette und ARI zueinander?
