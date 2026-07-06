# 04 – Lineare / Polynomiale Regression

Datensatz: **`data_regression.csv`** (400 Punkte, Spalten `index, x, y`, mit Kopfzeile).
Erzeugt mit `daten_erzeugen.py` aus der wahren Funktion
`y = 1.5 + 0.8·x − 0.5·x² + 0.3·x³ + 1.0·cos(x) + Rauschen`, `x ∈ [−2, 2]`.
(Die CSV liegt bereits im Ordner; bei Bedarf mit `python daten_erzeugen.py` neu erzeugen.)

## Aufgabe 1 – `aufgabe_1_ergaenzen.py` (Code ergänzen, sklearn)
Polynomiale Regression mit `ColumnTransformer` (PolynomialFeatures Grad 3 + `cos`).
Ergänze:
- a) das **Laden der CSV** mit `np.genfromtxt(...)` (`# TODO`),
- b) die **Summe der quadrierten Residuen (SSR)** auf den Testdaten (`# TODO`).

## Aufgabe 2 – `aufgabe_2_luecken.py` (Lücken füllen, von Hand)
Dieselbe Regression **ohne** sklearn-Modell, über die **Normalengleichung**
`β = (Xᵀ·X)⁻¹·Xᵀ·y`. Ersetze die `?` beim Aufbau der Feature-Matrix (Exponenten)
und in der Normalengleichung.

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Für Polynomgrade `1..8` werden Train- und Test-SSR berechnet und geplottet.
- Ergänze die Berechnung der **Test-SSR** (`# TODO`).

**Leitfragen:** Ab welchem Grad sinkt die Train-SSR immer weiter, während die Test-SSR
wieder steigt (Overfitting)? Welcher Grad passt zur wahren Funktion (Grad 3)?
