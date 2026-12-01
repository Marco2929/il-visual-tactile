# RTC-, Replanning- & Pose-Filter-Reaktivitäts-Ablation (`#0033` REL & `#0045` ABS)

**Datum:** 2026-12-01  
**Modelle:**
- **`#0033` REL Wrist + Δz** (`To=4`, `horizon=64`, `n_action_steps=32`, Ep 70, `epoch=0070-val_action_mse=0.028093.ckpt`)
- **`#0045` ABS Wrist + Δz** (`To=4`, `horizon=64`, `n_action_steps=32`, Ep 50, `epoch=0050-val_action_mse=0.028359.ckpt`)

**Test-Setup (Simulation, 5 ungesehene Validierungs-Episoden `[24, 58, 153, 219, 286]`):**
- Identische Executor-/FZI-Plant-Dynamik wie [eval_modules/dryrun.py](file:///home/mm/dev/il-visual-tactile/third_party/ManiFlow_Policy/ManiFlow/scripts/eval_modules/dryrun.py) (`20 Hz`, `500 Hz` Integration, **Controller `fzi_gain = 1.5` & Hand `hand_gain = 8.0 / 3.0 Hz` unverändert auf Baseline**).
- Drei Test-Modi je Konfiguration:
  1. **Open-Loop Dry-Run (OL):** feste Zeitachse, Demo-Observations.
  2. **Closed-Loop FZI-Plant Dry-Run (CL):** echte Proprio-/$\Delta z$-Rückkopplung des FZI-Arms.
  3. **Closed-Loop Step-Perturbation (Reaktivitäts-Test):** Bei $35\,\%$ der Episode (während des Abstiegs) wird die Folienhöhe $z_{\text{foil}}$ sprunghaft um **`+25 mm`** nach oben verschoben. Gemessen werden die Zeit bis zur ersten `5 mm` Reaktion im Command (`t_cmd5`) bzw. im ausgeführten Arm (`t_ex5`), die maximale erreichte Korrektur (`dZ_cmd` / `dZ_ex`, Ziel `+25 mm`) und der maximale Seam-Sprung nach der Störung (`pSeam`).
- **Produktionscode unverändert:** Alle Parameter wurden rein über den isolierten Ablations-Runner übergeben; `deploy.py`, `deploy_relative.py`, `rtc_utils.py`, `control_ur_tesollo_cartesian.py` und `dryrun.py` blieben auf ihren ursprünglichen Defaults (`min_eh=20, eps=2, rtc_eh=18, β=10.0, pose_hz=8.0`).

---

## 1. Ergebnisse: `#0033` REL Wrist + Δz (`deploy_relative.py`)

| Konfiguration | `min_eh` / `eps` | RTC (`eh` / `β`) | Pose-Filter | Replan | OL `Z_min` p50/worst | CL `Z_min` p50/worst | CL Seam / Pullback | `CV_act` | `speed_ratio` | Pert `t_cmd5` / `t_ex5` | Pert `dZ_cmd` / `dZ_ex` | Pert `pSeam` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (aktuell)** | `20` / `2` | `18` / `10.0` | `8.0 Hz` | `1.7 Hz` | `+17.2 / +10.3` | `+16.2 / +8.7` | `2.1 / -1.8 mm` | `0.325` | `0.847` | `1025 / 1425 ms` | `11.3 / 8.2 mm` | `2.7 mm` | PASS |
| **Mid-Reactive** ⭐ | `24` / `2` | `10` / `6.0` | `8.0 Hz` | `2.5 Hz` | `+18.7 / +2.9` | **`+6.5 / -1.8`** | `5.0 / -2.7 mm` | **`0.286`** | `0.790` | `1200 / 1850 ms` | **`13.3`** / `7.9 mm` | `6.9 mm` | PASS |
| **High-Reactive** | `27` / `1` | `6` / `4.0` | `8.0 Hz` | `4.0 Hz` | `+8.7 / +2.9` | `+16.3 / +4.0` | `5.9 / -3.6 mm` | `0.299` | `0.779` | `1425 / 1950 ms` | `8.2 / 5.9 mm` | `8.2 mm` | PASS |
| **Max-Reactive** | `29` / `1` | `4` / `3.0` | `8.0 Hz` | `6.6 Hz` | `+9.1 / +0.6` | `+10.8 / +2.7` | `6.5 / -3.1 mm` | `0.290` | `0.758` | `1600 / 2275 ms` | `8.1 / 4.5 mm` | `10.9 mm` | PASS |
| **Ctrl: High-Replan + alt-RTC** ⭐ | `27` / `1` | `18` / `10.0` | `8.0 Hz` | `4.0 Hz` | `+11.8 / -0.4` | `+10.1 / -5.6` | **`1.5 / -1.1 mm`** | `0.289` | `0.802` | `1150 / 1625 ms` | `10.1 / 7.7 mm` | **`1.9 mm`** | PASS |
| **Ctrl: High-Replan + `β=2.0`** | `27` / `1` | `6` / `2.0` | `8.0 Hz` | `4.0 Hz` | `+8.0 / +3.5` | `+15.4 / +4.4` | `7.9 / -4.3 mm` | `0.305` | `0.776` | `1575 / 2200 ms` | `6.8 / 5.6 mm` | `9.7 mm` | PASS |
| **Ctrl: High-Replan + `RTC=off`** | `27` / `1` | `off` | `8.0 Hz` | `4.0 Hz` | `+7.3 / +4.6` | `+12.5 / +3.9` | `9.3 / -4.9 mm` | `0.278` | `0.777` | `1750 / 2250 ms` | `6.1 / 3.7 mm` | `12.2 mm` | PASS |
| **Block 3: `Mid` + Filter `5.0 Hz`** | `24` / `2` | `10` / `6.0` | `5.0 Hz` | `2.5 Hz` | `+18.7 / +2.9` | `+9.8 / +1.7` | `4.3 / -3.4 mm` | `0.287` | `0.773` | `1325 / 1900 ms` | `12.1 / 7.3 mm` | `7.3 mm` | PASS |
| **Block 3: `Mid` + Filter `OFF`** | `24` / `2` | `10` / `6.0` | `OFF` | `2.5 Hz` | `+18.7 / +2.9` | **`+3.2 / -4.0`** | `4.8 / -2.9 mm` | `0.302` | `0.796` | `1225 / 1850 ms` | **`14.1 / 8.6 mm`** | `6.7 mm` | PASS |

*(Alle Läufe: `0` WS-Verletzungen, `0.0 %` Starvation.)*

---

## 2. Ergebnisse: `#0045` ABS Wrist + Δz (`deploy.py`)

| Konfiguration | `min_eh` / `eps` | RTC (`eh` / `β`) | Pose-Filter | Replan | OL `Z_min` p50/worst | CL `Z_min` p50/worst | CL Seam / Pullback | `CV_act` | `speed_ratio` | Pert `t_cmd5` / `t_ex5` | Pert `dZ_cmd` / `dZ_ex` | Pert `pSeam` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (aktuell)** | `20` / `2` | `18` / `10.0` | `8.0 Hz` | `1.7 Hz` | `+14.6 / -7.9` | `+8.5 / -6.3` | `3.6 / -2.3 mm` | **`0.264`** | `0.817` | `650 / 1150 ms` | `9.3 / 7.2 mm` | `3.9 mm` | PASS |
| **Mid-Reactive** ⭐ | `24` / `2` | `10` / `6.0` | `8.0 Hz` | `2.5 Hz` | `+5.3 / -7.0` | `+11.4 / -0.3` | `8.7 / -5.1 mm` | `0.284` | `0.792` | `650 / 1000 ms` | **`28.4 / 19.5 mm`** | `9.8 mm` | PASS |
| **High-Reactive** | `27` / `1` | `6` / `4.0` | `8.0 Hz` | `4.0 Hz` | `+9.1 / -4.3` | `+16.3 / -5.6` | `9.9 / -5.3 mm` | `0.294` | `0.757` | `650` / **`925 ms`** | `21.9 / 17.0 mm` | `13.1 mm` | PASS |
| **Max-Reactive** | `29` / `1` | `4` / `3.0` | `8.0 Hz` | `6.6 Hz` | `+7.9 / -2.7` | `+22.9 / -5.6` | `10.6 / -3.5 mm` | `0.327` | `0.749` | `600 / 1200 ms` | `23.4 / 15.9 mm` | `16.7 mm` | WARN |
| **Ctrl: High-Replan + alt-RTC** | `27` / `1` | `18` / `10.0` | `8.0 Hz` | `4.0 Hz` | `+7.3 / -7.4` | **`+9.3 / -0.5`** | **`2.8 / -1.4 mm`** | `0.291` | `0.773` | `650 / 1000 ms` | `16.2 / 12.0 mm` | **`4.0 mm`** | PASS |
| **Ctrl: High-Replan + `β=2.0`** | `27` / `1` | `6` / `2.0` | `8.0 Hz` | `4.0 Hz` | `+9.7 / -3.8` | `+17.0 / -8.8` | `12.0 / -7.1 mm` | `0.298` | `0.741` | `650 / 1050 ms` | `21.0 / 15.2 mm` | `18.8 mm` | WARN |
| **Ctrl: High-Replan + `RTC=off`** | `27` / `1` | `off` | `8.0 Hz` | `4.0 Hz` | `+9.4 / -2.2` | `+18.9 / -13.8` | `15.3 / -7.4 mm` | `0.316` | `0.741` | `800 / 1200 ms` | `21.9 / 12.9 mm` | `28.7 mm` | WARN |
| **Block 3: `Mid` + Filter `5.0 Hz`** | `24` / `2` | `10` / `6.0` | `5.0 Hz` | `2.5 Hz` | `+5.4 / -7.0` | `+12.0 / +0.6` | `8.9 / -4.9 mm` | `0.284` | `0.787` | `700 / 1050 ms` | `23.0 / 15.6 mm` | `9.5 mm` | PASS |
| **Block 3: `Mid` + Filter `OFF`** ⭐ | `24` / `2` | `10` / `6.0` | `OFF` | `2.5 Hz` | `+5.4 / -7.0` | `+10.9 / -0.3` | `9.2 / -4.4 mm` | `0.279` | `0.794` | **`600 / 950 ms`** | **`30.1 / 21.2 mm`** | `9.7 mm` | PASS |

*(Alle Läufe: `0` WS-Verletzungen, `0.0 %` Starvation.)*

---

## 3. Zentrale Erkenntnisse (für die Thesis-Ablation)

1. **Fundamentaler Unterschied zwischen `ABS` (`#0045`) und `REL` (`#0033`) bei hohem Replan-Takt:**
   - **`ABS` profitiert massiv von `Mid-Reactive` (`2.5 Hz`, `min_eh=24, rtc_eh=10, β=6.0`):**
     - Zeitgleiche Peak-Differenz `max(z_pert(t) - z_base(t))` steigt von **`7.2 mm` → `19.5 mm`** (`+170 %`).
     - **Phasenversatz-freie Gegenprüfung (`z_min_pert - z_min_base`, reiner Tiefpunkt-Anhub ohne Timing-Effekt):** steigt ebenfalls auf jeder einzelnen Episode — Median **`+4.8 mm` (Baseline)** → **`+8.1 mm` (`4 Hz + alt-RTC`)** → **`+11.6 mm` (`Mid-Reactive`, `+142 %`)** (`[2.7, 15.3, 12.0, 11.6, 4.8] mm`).
     - *Methodik-Hinweis:* In der Offline-Sim wird nur der Skalar `Δz` um `+25 mm` verschoben, während `wrist_rgb` weiter das Originalvideo zeigt (die Policy mittelt also physikalisch sinnvoll zwischen `Δz` = +25 mm und unverändertem Kamerabild ≈ `~12 mm`). Am echten Roboter ändert sich bei höherer Folie auch das Wrist-Bild.
   - **`REL` leidet bei >2.5 Hz + schwachem RTC unter „Re-Anchoring-Drag“:** Da `deploy_relative` jeden neuen Chunk am aktuellen, durch den FZI-Controller (`fzi_gain=1.5`) nachhinkenden Ist-Zustand `T_base` verankert, zieht häufiges Replanning (`4.0–6.6 Hz`) mit kurzem RTC (`eh ≤ 6`) oder `RTC=off` den Seam zurück (`pb = -3.6` bis `-4.9 mm`), senkt `speed_ratio` (`0.847 → 0.758`) und halbiert sogar die Störungskorrektur (`8.2 mm → 3.7 mm`)!
   - **Lösung für `REL`:** `Mid-Reactive` (`2.5 Hz`, `rtc_eh=10, β=6.0`) senkt das Corner-Cutting um ~10 mm (`CL Z_p50` von `+16.2` auf **`+6.5 mm`**, bestes `CV_act = 0.286`), während `High-Replan + alt-RTC` (`4.0 Hz`, `rtc_eh=18, β=10.0`) den glattesten Seam überhaupt (`1.5 mm`, `hand_desync = 4.7°`) liefert.

2. **Direkter Beweis für die Notwendigkeit von abgestimmtem RTC (Kontroll-Runs):**
   - **Zu starkes RTC bremst (`Ctrl: alt-RTC` bei `4.0 Hz` auf `#0045`):** Trotz 4-Hz-Replanning bleibt die Korrektur bei `12.0 mm` hängen (vs. `19.5 mm` mit `rtc_eh=10, β=6`), hält dafür den Seam bei `2.8 mm`.
   - **Kein RTC zerstört Glätte & Reaktivität (`Ctrl: RTC=off` bei `4.0 Hz`):** Seam springt auf `15.3 mm` (bis `28.7 mm` bei Störung!), `CL Z` rutscht auf `-13.8 mm` (`WARN`), und selbst die Reaktionszeit verschlechtert sich (`t_cmd5 = 800 ms` bei ABS, `1750 ms` bei REL), weil inkonsistente Chunks gegeneinander arbeiten.
   - **Über-Replanning (`Max-Reactive`, `6.6 Hz`):** Bringt keinen Gewinn gegenüber `2.5–4.0 Hz`, verschlechtert bei ABS das Corner-Cutting auf `+22.9 mm` (`WARN`) und verdoppelt die Seam-Sprünge (`16.7 mm`).

3. **Pose-Filter (`SMOOTHER_CUTOFF_HZ` auf `Mid-Reactive`):**
   - **`5.0 Hz`:** Verschlechtert Reaktionszeit (+50–125 ms) und Korrekturamplitude (`-3.9 mm` bei ABS) ohne nennenswerten Glätte-Gewinn → **nicht empfehlenswert**.
   - **`OFF`:** Spart `~50 ms` Latenz und steigert die Korrektur weiter (`#0045`: `21.2 mm` / `85 %`; `#0033`: `CL Z = +3.2 / -4.0 mm`), erhöht aber bei REL `CV_act` leicht (`0.286 → 0.302`).
   - **`8.0 Hz` (aktueller Default):** Sehr nah an `OFF`, schützt aber die reale UR10e-Hardware zuverlässig gegen hochfrequentes Zittern.

---

## 4. Konkrete Parameter-Empfehlung für Real-Robot A/B-Tests

| Ziel / Policy | `min_execution_horizon` | `cooldown_epsilon` | `rtc_execution_horizon` | `rtc_max_guidance` | `SMOOTHER_CUTOFF_HZ` | Erwartetes Verhalten |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Aktuelle Baseline (beibehalten als Default)** | `20` | `2` | `18` | `10.0` | `8.0 Hz` | Sehr glatt (`Seam 2.1–3.6 mm`), träger bei plötzlichen Störungen |
| **Empfehlung `Mid-Reactive` (`#0045` ABS & `#0033` REL)** ⭐ | **`24`** | **`2`** | **`10`** | **`6.0`** | **`8.0 Hz`** | **Bester Sweet-Spot:** `2.5 Hz` Replanning, `2.7×` stärkere Störungskorrektur bei ABS (`19.5 mm`), `-10 mm` weniger Corner-Cutting bei REL (`+6.5 mm`), `PASS` in allen Metriken |
| **Empfehlung Ultra-Smooth `REL` (`#0033`)** | **`27`** | **`1`** | **`18`** | **`10.0`** | **`8.0 Hz`** | `4.0 Hz` Replanning bei extrem glattem Seam (`1.5 mm`, `hand_desync 4.7°`) |

*(Rohdaten & Runner-Skript: [rtc_reactivity_results.json](file:///home/mm/.gemini/antigravity-cli/brain/3e6864ea-ffef-42d6-ada0-96c6dac21a1c/scratch/rtc_reactivity_results.json), [run_rtc_reactivity_ablation.py](file:///home/mm/.gemini/antigravity-cli/brain/3e6864ea-ffef-42d6-ada0-96c6dac21a1c/scratch/run_rtc_reactivity_ablation.py).)*
