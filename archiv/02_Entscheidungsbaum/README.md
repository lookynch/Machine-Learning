# 02 – Entscheidungsbäume

Entscheidungsbäume funktionieren für **Klassifikation** und **Regression**.
Wir nutzen zwei Datensätze, die als CSV vorliegen und mit `numpy.genfromtxt` gelesen
werden (jeweils Merkmale + `target` in der letzten Spalte):

- Klassifikation: **`breast_cancer.csv`** – 569 Fälle, 30 Merkmale, 2 Klassen.
- Regression: **`diabetes.csv`** – 442 Patienten, 10 Merkmale, Zielwert = Krankheitsverlauf.

(CSVs neu erzeugen: `python daten_erzeugen.py`.)

## Aufgabe 1 – `aufgabe_1_luecken.py` (Lücken füllen)
Trainiere einen `DecisionTreeClassifier` auf Breast Cancer. Ersetze die `?`
(`max_depth`, `fit`, `predict`, `accuracy_score`) sinnvoll.

## Aufgabe 2 – `aufgabe_2_ergaenzen.py` (Code ergänzen)
Regression auf Diabetes. Ergänze (`# TODO`):
- einen `DecisionTreeRegressor` (fit + predict),
- ein Vergleichsmodell `LinearRegression`,
- die Kennzahlen **MSE** und **R²** (`mean_squared_error`, `r2_score`) für beide Modelle.

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Für `max_depth = 1..15` werden Train- und Test-Accuracy berechnet und geplottet.
- Ergänze die Berechnung der **Test-Accuracy** (`# TODO`).

**Leitfragen:** Ab welcher Tiefe steigt die Train-Accuracy weiter, während die
Test-Accuracy stagniert oder fällt? Woran erkennt man **Overfitting** in der Kurve?
Welche Tiefe würdest du wählen?
