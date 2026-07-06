# Übungsaufgaben Maschinelles Lernen

Selbst erstellte Python-Übungen zum Kurs *Maschinelles Lernen* (Semester 2).
Die Aufgaben orientieren sich an den Original-Übungen, verwenden aber **andere Werte,
Datensätze und Parameter**, damit man das Gelernte an neuen Beispielen üben kann.

## Aufbau

Pro Verfahren gibt es einen Überordner mit mehreren Aufgaben und einem Unterordner
`loesungen/` mit vollständigen Musterlösungen:

| Ordner | Verfahren | Typ |
|--------|-----------|-----|
| `01_KNN` | k-Nächste-Nachbarn | Klassifikation |
| `02_Entscheidungsbaum` | Entscheidungsbäume | Klassifikation + Regression |
| `03_Logistische_Regression` | Logistische Regression (manuell, Gradient Ascent) | Klassifikation |
| `04_Regression` | Lineare / Polynomiale Regression | Regression |
| `05_SVM` | Support Vector Machine | Klassifikation |
| `06_Clustering_GMM` | Gaussian Mixture Model + EM | Clustering |
| `07_ROC_Kurve` | ROC-Kurve & AUC (Modellbewertung) | Klassifikation |

Jeder Ordner enthält eine eigene `README.md` mit den Aufgabenstellungen.

## Aufgabentypen

Die Dateinamen zeigen den Aufgabentyp an:

- **`*_luecken.py`** – Im Code stehen `?`-Platzhalter. Ersetze jedes `?` durch eine
  **sinnvolle Variable oder einen sinnvollen Wert**, sodass das Skript korrekt läuft.
- **`*_ergaenzen.py`** – An den mit `# TODO` markierten Stellen sollst du **selbst einige
  Codezeilen schreiben** (z. B. eine Formel, eine Schleife, eine Auswertung).
- **`*_experiment.py`** – Weiterführende Aufgaben: Parameter variieren, Verfahren
  vergleichen, Ergebnisse plotten und interpretieren.

Die `*_luecken.py`- und `*_ergaenzen.py`-Dateien sind **absichtlich unvollständig**:
Solange du die `?`/`# TODO`-Stellen nicht gefüllt hast, brechen sie mit einem Fehler ab
(z. B. `SyntaxError` bei `?`) oder liefern nur `None`/Platzhalter-Ausgaben. Erst mit
korrekter Lösung läuft alles sauber durch. Die `*_experiment.py`-Dateien laufen bereits;
hier geht es ums **Variieren, Vergleichen und Interpretieren** (Leitfragen in der
jeweiligen Ordner-`README.md`) – eine kleine `# TODO`-Stelle ist aber auch dort zu ergänzen.
Vergleiche dein Ergebnis anschließend mit der passenden Datei in `loesungen/`.

## Einrichtung

```bash
pip install -r requirements.txt
```

Benötigt Python 3.10+ mit `numpy`, `scikit-learn`, `matplotlib` (**kein pandas**).

**Alle Eingabedaten liegen als CSV-Datei vor und werden in den Aufgaben/Lösungen
ausschließlich mit `numpy.genfromtxt` eingelesen** – es werden dort keine
`sklearn.datasets.load_*`-Funktionen o. Ä. verwendet. Die CSVs liegen bereits in den
jeweiligen Ordnern; das dortige `daten_erzeugen.py` kann sie bei Bedarf neu erstellen
(dieses Generatorskript – und nur dieses – nutzt sklearn bzw. einen Zufallsgenerator).

## Ausführen

```bash
# In den jeweiligen Ordner wechseln und starten, z. B.:
python 01_KNN/loesungen/aufgabe_1_loesung.py
```

Die Skripte öffnen matplotlib-Fenster (`plt.show()`). Möchtest du sie ohne Fenster
nur auf Fehler prüfen, setze das Agg-Backend:

```bash
# PowerShell
$env:MPLBACKEND="Agg"; python 01_KNN/loesungen/aufgabe_1_loesung.py
```
