# 05 – Support Vector Machine (SVM)

Datensatz: **Iris** aus **`iris.csv`** (4 Merkmale + `target` in der letzten Spalte),
gelesen mit `numpy.genfromtxt`. Wir nutzen nur Klassen 1 & 2 (versicolor/virginica) und die
Merkmale `petal length` (Index 2) und `petal width` (Index 3). Zielkodierung:
versicolor → 0, virginica → 1. Diese beiden Klassen überlappen leicht – dadurch werden
Margin und Support-Vektoren gut sichtbar. (CSV neu erzeugen: `python daten_erzeugen.py`.)

## Aufgabe 1 – `aufgabe_1_luecken.py` (Lücken füllen)
Trainiere eine `svm.SVC` und plotte Entscheidungsgrenze, Margins und Support-Vektoren.
Ersetze die `?` (zweites Merkmal, `kernel`, `C`, `fit`).

## Aufgabe 2 – `aufgabe_2_ergaenzen.py` (Code ergänzen)
Das Modell ist bereits trainiert. Ergänze die **Visualisierung** (`# TODO`):
- Gitter (`meshgrid`) über den Merkmalsraum,
- `Z = clf.decision_function(...)` auf dem Gitter (mit `reshape`),
- Support-Vektoren hervorheben.

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Vergleiche Kernel (`linear`, `rbf`, `poly`) und Werte für `C`.
- Ergänze die Anzahl der Support-Vektoren (`# TODO`).

**Leitfragen:** Welcher Kernel trennt am besten? Wie ändert sich die Anzahl der
Support-Vektoren mit größerem/kleinerem `C`? Was bedeutet ein großes `C` für die Margin?
