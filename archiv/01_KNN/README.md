# 01 – k-Nächste-Nachbarn (KNN)

Datensatz: **Wine** – 178 Weine, 13 Merkmale, 3 Klassen. Die Daten liegen in
**`wine.csv`** (13 Merkmalsspalten + `target` in der letzten Spalte) und werden mit
`numpy.genfromtxt` eingelesen. Wir verwenden zwei Merkmale: `alcohol` (Index 0) und
`flavanoids` (Index 6). (CSV neu erzeugen: `python daten_erzeugen.py`.)

## Aufgabe 1 – `aufgabe_1_luecken.py` (Lücken füllen)
Baue eine KNN-Pipeline mit Skalierung. Ersetze jedes `?` durch eine sinnvolle
Variable/einen sinnvollen Wert (Merkmalsauswahl, `stratify`, `n_neighbors`, `fit`,
`predict`, `accuracy_score`), sodass am Ende eine Genauigkeit ausgegeben wird.

## Aufgabe 2 – `aufgabe_2_ergaenzen.py` (Code ergänzen)
Der Code bis zur Vorhersage ist vorgegeben.
- a) Berechne die **Konfusionsmatrix von Hand** (3×3-Matrix, Schleife über die Testpunkte).
- b) Berechne dieselbe Matrix mit `sklearn.metrics.confusion_matrix` und vergleiche.

## Aufgabe 3 – `aufgabe_3_experiment.py` (Experiment)
Die Accuracy wird für `k = 1..50` und für `weights="uniform"` berechnet und geplottet.
- Ergänze eine zweite Kurve für `weights="distance"` (`# TODO`).
- Lass dir jeweils das beste `k` ausgeben.

**Leitfragen:** Bei welchem `k` ist die Genauigkeit am höchsten? Was passiert für sehr
kleines `k` (z. B. 1) und sehr großes `k`? Ändert `weights="distance"` das Ergebnis spürbar?
