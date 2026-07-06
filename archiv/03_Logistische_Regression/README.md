# 03 – Logistische Regression (von Hand)

Logistische Regression, selbst implementiert mit **Gradient Ascent** (kein sklearn-Modell
für die Kernaufgaben). Datensatz: **Iris** aus **`iris.csv`** (4 Merkmale + `target` in
der letzten Spalte), gelesen mit `numpy.genfromtxt`. Wir nutzen nur Klassen 1 & 2
(versicolor/virginica) und ein Merkmal: `petal length` (Index 2). Zielkodierung:
Klasse 2 → 1, Klasse 1 → 0. (CSV neu erzeugen: `python daten_erzeugen.py`.)

Kernformeln:
- Sigmoid: `p(β, X) = 1 / (1 + exp(-(X · β)))`
- Gradient der Log-Likelihood: `∇β = Xᵀ · (y − p(β, X))`
- Update-Schritt (Gradient **Ascent**): `β ← β + η · ∇β`

## Aufgabe 1 – `aufgabe_1_luecken.py` (Lücken füllen)
Ersetze die `?` in Sigmoid, Gradient und Update-Schritt. Danach soll das Skript
trainieren, die Test-Genauigkeit ausgeben und die Sigmoid-Kurve plotten.

## Aufgabe 2 – `aufgabe_2_ergaenzen.py` (Code ergänzen)
Sigmoid und Gradient sind vorgegeben. Ergänze (`# TODO`):
- die **Trainingsschleife** (Gradient-Ascent-Update über `max_iter` Iterationen),
- die **Test-Auswertung** (`y_pred_test`, `test_acc`).

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Trainiere für mehrere Lernraten `η` und plotte die Log-Likelihood pro Iteration.
- Ergänze das Anhängen des aktuellen Log-Likelihood-Werts (`# TODO`).

**Leitfragen:** Welche Lernrate konvergiert am schnellsten? Was passiert bei einer zu
großen Lernrate? Wie unterscheidet sich das Ergebnis vom sklearn-`LogisticRegression`
(siehe Kommentar in der Datei)?
