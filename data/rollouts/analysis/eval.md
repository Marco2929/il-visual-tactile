# Rollout Höhen-Setup & Evaluierungs-Referenz

Kompakte Übersicht über den physischen Aufbau der drei Teststufen, die gemessene Testhöhe und den direkten Abgleich mit den Datensätzen (B-Säule & A-Säule).

---

## 1. Unterste Schicht (`folien_unten` / Prompt: `3` "Palette untere Hoehe")
* **Physischer Aufbau:** **1 Schicht B-Säulen** liegt in der Kiste, Folie liegt darauf.
* **Gemessene Testhöhe:** **$z \approx -413 \dots -423\,\text{mm}$** (Live: **$-413.1\,\text{mm}$**)
* **Vergleich mit Datensatz (unterste Lage L3):**
  * **B-Säule:** **Exakte Punktlandung!** (Datensatz: $-416.7\,\text{mm}$, Abweichung nur **$+3.6\,\text{mm}$**).
  * **A-Säule:** **Optimal im Trainingsbereich** (Datensatz: $-431.3\,\text{mm}$, Abweichung nur **$+1.8\,\text{cm}$**, voll im Toleranzband von $-460 \dots -411\,\text{mm}$).

---

## 2. Mittlere Schicht (`folien_mitte` / Prompt: `2` "Palette Zwischenhoehe")
* **Physischer Aufbau:** **Noch eine Schicht B-Säulen** draufgelegt (insgesamt 2 Schichten B-Säulen), Folie darauf.
* **Gemessene Testhöhe:** **$z \approx -360\,\text{mm}$** (ca. $+5.5\,\text{cm}$ über unten).
* **Vergleich mit Datensatz (unterste Lage L3):**
  * **B-Säule:** **Exakte Punktlandung!** (Datensatz: $-354.9\,\text{mm}$, Abweichung nur **$-5.1\,\text{mm}$**).
  * **A-Säule:** Liegt ca. **$6\,\text{cm}$ tiefer** als im Training (Datensatz: $-299.0\,\text{mm}$).
  * **Eval-Ziel:** Testet gezielt die **Höhen-Generalisierung** der Policy (Prüfen, ob die Policy die A-Säule auch $6\,\text{cm}$ tiefer zuverlässig greift).

---

## 3. Oberste Schicht (`folien_oben` / Prompt: `1` "Palette Nominalhoehe")
* **Physischer Aufbau:** Eine Schicht weniger als unten (also **alle Teile raus**), **24 cm Monitor-Karton** hineinstellen, Folie oben auflegen.
* **Erwartete Testhöhe:** **$z \approx -237 \dots -242\,\text{mm}$** (Live gemessen mit Monitor-Karton am Boden: **$-242.3\,\text{mm}$**; bzw. mit Inlay/Zwischenlage bis **$-186\,\text{mm}$**).
* **Vergleich mit Datensatz (unterste Lage L3):**
  * **A-Säule:** **Exakter Volltreffer!** (Datensatz: $-186.5\,\text{mm}$, Abweichung nahezu **$0\,\text{cm}$**).
  * **B-Säule:** Liegt im oberen Bereich (Datensatz: $-158.0\,\text{mm}$, Abweichung ca. $-2.8\,\text{cm}$).

---

## Rollout-Prompts im Terminal
* `1` $\to$ **Palette Nominalhoehe** (oberste Schicht)
* `2` $\to$ **Palette Zwischenhoehe** (mittlere Schicht)
* `3` $\to$ **Palette untere Hoehe** (unterste Schicht)

### Spezielle Test-Varianten:
* Links / Mitte / Rechts: `"Palette Nominalhoehe links|mitte|rechts"`
* Retry bei Abrutschen: `"Palette Nominalhoehe retry"`
* Höhenvariation: `"Palette Nominalhoehe increased"` / `"Palette Nominalhoehe lowered"`

---

## Schnellcheck vor Teststart
```bash
python3 data/rollouts/tools/compare_foil_height.py
```
*(Zeigt die ZED-2i Live-Höhe mit direktem L3-Vergleich an).*

---

## 4. Evaluierungs-Matrix & Test-Katalog *(Stand: 2026-12-04)*

### 3-Tier Evaluierungs-Strategie
* **Tier 0 (Kurzcheck, ~3–5 Runs, ~5 min):**
  * Nur für Negativ-Kontrollen / schnellen Ausschluss-Check („crasht oder driftet das Modell?“).
* **Tier 1 (Grobscreening, $N=1$ Run pro Bedingung, ~10–12 Runs, ~15 min):**
  * Schnelle Validierung über die relevanten Paletten-/Startpositionen + 1× Störung/Retry.
  * Ziel: Belastbarer Erstvergleich und sauberes Aussortieren schwächerer Modelle.
* **Tier 2 (Tiefen-Benchmark, $N=3$ Runs pro Bedingung, ~30–36 Runs, ~45–60 min):**
  * Nur für die **1–2 Finalisten** (Success Rate $0/3, 1/3, 2/3, 3/3$, Tempo, Robustheit & Reaktivität).

*(Hinweis zum Setup: Für die Policy zählen physisch die Paletten-/Folienhöhe, die Folienlage `L1–L3` und die Startposition `P1..P5`, nicht die reine Text-Bezeichnung im Preset.)*

#### Modell-Zuordnung nach Datensatz (Tier 0 / Tier 1 / Tier 2)

| Datensatz | Checkpoint / Modell | Aktionsraum | Sensoren / Features | Tier | Primäre Forschungsfrage |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`foil_lifting_box.zarr`** (`State+1`) | **`#0014`** (`0014_abs_wrist_pc`, Ep. 30) | ABS | Wrist + Top-PC ($T_o=2$) | **Tier 1** *(Start-Baseline)* | Referenz für Success-Rate, Tempo & Stabilität ggü. `inv_ctrl_k20` |
| **`…_recorded_action.zarr`** (`RecAct`) | `#0015` (ABS) / `#0022` (REL) | ABS / REL | Wrist + Top-PC ($T_o=2$) | **— (abgeschlossen)** | 2/2 Boden-Kollisionen (+15 cm Boden-Vorhalt) bereits dokumentiert |
| **`…_inv_ctrl_k20.zarr`** *(Stufe 1: A/B)* | **`#0033`** (Ep. 70) / **`#0045`** (Ep. 50) | REL / ABS | Wrist + $\Delta z$ ($T_o=4$) | **Tier 1** → **Sieger: Tier 2** | ABS vs. REL bei identischer Sensorik (`Wrist + Δz`) |
| **`…_inv_ctrl_k20.zarr`** *(Stufe 1: FLARE)* | **`#0050`** (REL, Ep. 60) / **`#0052`** (ABS, Ep. 70) | REL / ABS | Wrist + $\Delta z$ + FLARE ($T_o=4$) | **Tier 1** → **Sieger: Tier 2** | Bringt FLARE (+Dyn/+Geom, 0 ms Overhead) echte Hardware-Verbesserung? |
| **`…_inv_ctrl_k20.zarr`** *(Stufe 2: RTC)* | **Sieger aus Stufe 1** (`20/18/β=10` vs. `24/10/β=6`) | — | nur Inferenz-Parameter | **Tier 1** *(Störung/Retry)* | Reaktivität & Naht-Glätte durch Mid-Reactive-RTC |
| **`…_inv_ctrl_k20.zarr`** *(Stufe 3: Perception)* | **`#0032`** (ABS, $T_o=2$, Ep. 70) / **`#0035`** (REL, $T_o=4$, Ep. 70) | ABS / REL | Wrist + Top-PC | **Tier 1** *(Tier 2 falls besser als $\Delta z$)* | Ersetzt 1D-$\Delta z$ die volle 3D-Punktwolke am Roboter? |
| **`…_inv_ctrl_k20.zarr`** *(Negativ-Kontrolle)* | **`#0039`** (REL, Ep. 70) / **`#0040`** (ABS, Ep. 40) | REL / ABS | Nur Wrist ($T_o=4$) | **Tier 0** *(3–5 Runs, ESC bereit)* | Beleg für Z-Drift / Floor-Overshoot ohne Höhenanker |
| **`…_inv_ctrl_k20.zarr`** *(Optional: $T_o$)* | `#0032` ($T_o=2$) vs. `#0036` ($T_o=4$) bzw. $T_o=2$ auf Sieger | — | $T_o=2$ vs. $T_o=4$ | **Tier 1** *(optional am Schluss)* | Rechtfertigen 2 Extra-Frames den Aufwand? |

> **Progress-Head:** Durchgängig **`prg_0008_mt_sqrt_inv`** (Shadow-Mode / Stop-Monitor).

### Test-Katalog für Tier 1 ($N=1$) & Tier 2 ($N=3$)

| Block | Variation | Konkrete Bedingungen | Tier 1 ($N=1$) | Tier 2 ($N=3$) | Fokus |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **A. Startpositionen** | 5 Positionen (Anker: A-Säule, `L1`) | `P1` (Mitte), `P2` (VL), `P3` (VR), `P4` (HL), `P5` (HR) | 5 Runs | 15 Runs | XY-Generalisierung & sauberes Eintauchen |
| **B. Folien-Layer** | 3 Lagen auf `P1` (A-Säule) | *(L1 oben)*, **`L2`** (Zwischenlage), **`L3`** (Bodenfolie) | +2 Runs | +6 Runs | Vereinzelung & Tiefenstaffelung über 3 Lagen |
| **C. Palettenhöhe** | 2 weitere Höhen auf `P1` | z. B. tiefer + höher (je nach Start-Setup) | +2 Runs | +6 Runs | Z-Höhen-Generalisierung ohne Crash |
| **D. Bauteil-Variation** | 2 weitere Bauteile auf `P1` | *(A-Säule)*, B-Säule, Heckleuchte | +2 Runs | +6 Runs | Visuelle Robustheit ggü. Bauteilgeometrie |
| **E. Reaktivität / Retry** | Störung auf `P1` | Folie beim Hochheben leicht entziehen / verrutschen | +1 Run | +3 Runs | Erkennt Folienverlust & greift nach |
| **Gesamt** | **Kompletter Durchlauf** | **Alle 5 Blöcke** | **12 Runs (~15 min)** | **36 Runs (~50 min)** | Vergleichbare Success-Rate, Tempo & Verhalten |

### In-Episode Abbruch- & Bewertungskriterien
* **Maximales Zeitfenster (Timeout):** 20 Sekunden (400 Schritte bei 20 Hz).
* **Greifversuche (Retries pro Run):** Maximal 2 Versuche.
  * Erster Griff daneben, setzt selbstständig nach und greift innerhalb von 20s $\rightarrow$ **Erfolg mit Retry**.
  * Nach 2 Fehlversuchen oder 20s keine Folie gegriffen $\rightarrow$ **Fehlschlag (Fail)**.
* **Reaktivitäts-Bewertung:**
  * **Stufe 1 (Voll reaktiv):** Erkennt Folienentzug, bricht Aufwärtsbewegung ab, senkt sich ab und greift erneut.
  * **Stufe 2 (Teil-reaktiv):** Reagiert auf Entzug (z. B. Hand schließt/öffnet), findet Folie jedoch nicht vor Timeout.
  * **Stufe 3 (Open-Loop):** Fährt Trajektorie mit leerer Hand stur bis zum oberen Endpunkt ab.

