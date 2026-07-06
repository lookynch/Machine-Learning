# 07 – ROC-Kurve & AUC

Die **ROC-Kurve** (Receiver Operating Characteristic) bewertet einen binären
Klassifikator über **alle möglichen Schwellenwerte** hinweg. Sie trägt die
**Richtig-Positiv-Rate (TPR)** gegen die **Falsch-Positiv-Rate (FPR)** auf:

- `TPR = TP / (TP + FN)` (Anteil erkannter Positiver)
- `FPR = FP / (FP + TN)` (Anteil fälschlich positiver Negativer)

Die **AUC** (Area Under Curve) fasst die Kurve zu einer Zahl zusammen: 1.0 = perfekt,
0.5 = Zufall (Diagonale).

Datensatz: **`roc_data.csv`** (Breast Cancer, 30 Merkmale + `target` in der letzten
Spalte, 2 Klassen), gelesen mit `numpy.genfromtxt`. (CSV neu erzeugen: `python daten_erzeugen.py`.)

## Aufgabe 1 – `aufgabe_1_luecken.py` (Lücken füllen)
Trainiere eine logistische Regression, hol dir die **Wahrscheinlichkeiten** für die
positive Klasse und erzeuge ROC-Kurve + AUC mit `roc_curve`/`roc_auc_score`.
Ersetze die `?` (Spaltenindex der positiven Klasse, wahre Labels, Scores).

## Aufgabe 2 – `aufgabe_2_ergaenzen.py` (Code ergänzen)
Berechne die ROC-Kurve **von Hand**: laufe über alle Schwellenwerte und bestimme je
Schwelle TPR und FPR (`# TODO`). Vergleiche die selbstgebaute Kurve anschließend mit
`sklearn`.

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Vergleiche die ROC-Kurven mehrerer Klassifikatoren (LogReg, KNN, Entscheidungsbaum)
in einem Plot. Ergänze die Score-Berechnung pro Modell (`# TODO`).

**Leitfragen:** Welcher Klassifikator hat die größte AUC? Wo liegt ein guter
Arbeitspunkt (Schwellenwert)? Warum ist die AUC bei unbalancierten Klassen
aussagekräftiger als die reine Accuracy?
