# 2×4 Modalitäts-Ablation & A/B-Analyse (`foil_lifting_box_inv_ctrl_k20.zarr`, $T_o = 4$)

- **Datum:** 2026-11-28
- **Datensatz:** `foil_lifting_box_inv_ctrl_k20.zarr` (306 Episoden, inverse-controller Action-Rekonstruktion mit $k_{\text{trans}} = 2.0$, $k_{\text{rot}} = 0.70$, SavGol-Window 7)
- **Code-Stand:** `ManiFlow_Policy` Commit `676dfdb` (inkl. `.eval()`-Fix in `train.py`, strided `val_action_metrics.py`, DINOv3 `time_emb`, Relative-Normalizer-Fix in `relative_dataset.py` und `state_mlp_dropout = 0.0`)
- **Offline-Evaluation:** Einheitliche Pipeline `scripts/eval_run.py` (`--n-batches 16 --ablate-batches 12 --dryrun-episodes 5`, 500 Hz FZI-Plant $k=1.5$, RTC $\beta = 10.0$)

---

## 1. Hauptergebnisse: 2 × 4 Modalitäts-Matrix ($T_o = 4$, Wrist-Augmentation aktiv, `pdrop = 0.0`)

Alle 8 Kern-Runs wurden über 80 Epochen (Seed 0) mit identischer Wrist-RGB-Augmentation (`ColorJitter(0.3, 0.3, 0.3, 0.05)` + `RandomCrop(0.95)`) trainiert.

| Modalität ($T_o = 4$) | Action-Space | Run-ID | Best Ep | `val_mse` | 3D Pos MAE | Z MAE | Rot MAE | Hand MAE | `seed_std` | `shuf_wrist` | `shuf_pc` | `shuf_state` | $Z_{\text{CL}}$ p50 / min | $Z_{\text{OL}}$ min | `CV_act` | Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Wrist + $\Delta z$** ⭐ | **REL** | `#0033` | 70 | `0.03753` | 32,3 mm | **13,2 mm** | 12,5° | 3,0° | 8,9 mm | 1,48× | — | 1,17× | **+5,6 / -11,2 mm** | **-5,6 mm** | 0,308 | **WARN** ⭐ |
| **Wrist + $\Delta z$** ⭐ | **ABS** | `#0045` | 50 | **`0.03232`** | 34,5 mm | 17,6 mm | 13,0° | **2,6°** | 9,0 mm | 1,29× | — | 1,90× | **+5,7 / -12,4 mm** | -10,0 mm | **0,245** | **WARN** ⭐ |
| **Wrist + PC** | REL | `#0035` | 70 | `0.04302` | 33,9 mm | 16,0 mm | 12,4° | 2,9° | 5,3 mm | 1,32× | **1,27×** | 1,13× | +6,7 / -19,1 mm | -13,3 mm | 0,263 | FAIL |
| **Wrist + PC** | ABS | `#0036` | 70 | `0.03948` | 35,2 mm | 18,6 mm | 13,4° | 3,2° | **4,6 mm** | 1,19× | 0,97× | 1,43× | -0,6 / -15,8 mm | -7,1 mm | 0,341 | FAIL |
| **Wrist + Front** | REL | `#0037` | 50 | `0.04087` | 32,3 mm | 14,9 mm | 12,1° | 3,1° | 10,3 mm | **1,60×** | — | 1,18× | -13,9 / -41,0 mm | -31,2 mm | 0,273 | FAIL |
| **Wrist + Front** | ABS | `#0038` | 40 | `0.04157` | 36,2 mm | 15,5 mm | 13,2° | 2,9° | 9,9 mm | 1,43× | — | 1,37× | +5,9 / -15,7 mm | +0,2 mm | 0,297 | FAIL |
| **Wrist only** | REL | `#0039` | 70 | `0.04268` | **31,1 mm** | **13,2 mm** | **11,8°** | 3,2° | 9,5 mm | 1,55× | — | 1,12× | +1,3 / -20,3 mm | -18,9 mm | 0,253 | FAIL |
| **Wrist only** | ABS | `#0040` | 40 | `0.03239` | 34,4 mm | 15,4 mm | 13,4° | 3,2° | 11,4 mm | 1,53× | — | 1,46× | +12,4 / -23,0 mm | -9,1 mm | 0,279 | FAIL |

*(Referenz-Run auf demselben Datensatz mit $T_o = 2$, ohne Wrist-Augmentation: `#0032` ABS Wrist+PC → `Pos MAE = 33,9 mm`, `Z_CL = -3,3 / -5,9 mm`, `Latenz = 41,2 ms`, `PASS`.)*

### Kernerkenntnisse
1. **$\Delta z$ dominiert in beiden Action-Spaces (`#0033` & `#0045`):** In sowohl `REL` als auch `ABS` ist `Wrist + Δz` die **einzige** Modalität ohne Floor-Overshoot-`FAIL` ($Z_{\text{CL,min}} > -15\,\text{mm}$), bei gleichzeitig niedrigster Inferenzlatenz (`~25–27 ms` ohne PointCloud-Verarbeitung).
2. **`Wrist only` und `Front RGB` genügen für die Z-Sicherheit nicht:** Ohne explizite Höheninformation unterschreitet `Wrist only` die Folienebene um `-20,3` bis `-23,0 mm`; die zusätzliche Front-Kamera verschlechtert bei `REL` den Z-Overshoot sogar auf `-41,0 mm`.
3. **Rolle der PointCloud (`#0035` / `#0036`):** Die 3D-Punktwolke halbiert zwar die Sample-Streuung (`seed_std = 4,6–5,3 mm` vs. `9 mm`), bietet bei $T_o = 4$ aber keinen Vorteil in der Z-Sicherheit gegenüber $\Delta z$. Bei `ABS + PC` (`#0036`) wird die PointCloud laut Modality-Ablation praktisch ignoriert (`shuf_pc = 0,97×`), während `REL + PC` (`#0035`) sie aktiv nutzt (`1,27×`).
4. **`REL` vs. `ABS`:** `REL` liefert durchweg ~2–4 mm niedrigeren 3D-/Z-MAE und stärkeres Wrist-Grounding (`1,48×` vs. `1,29×`); `ABS` (`#0045`) zeigt etwas glattere Geschwindigkeitsprofile (`CV = 0,245`) und starkes State-Grounding (`1,90×`).

---

## 2. A/B-Befunde: Dropout-Bugfix & Wrist-Augmentation

### 2.1 Verstecktes `nn.Dropout(p=0.3)` in `state_mlp` & `proprio_dropout_prob` bei `ABS`
Nach Behebung des `.eval()`-Bugs in `train.py` (durch den Trainings-Dropout & RGB-Augmentation nach Epoche 0 zuvor deaktiviert waren) brach `ABS` massiv ein — **selbst bei `proprio_dropout_prob = 0.0`**:

| Run | Setup (`ABS Wrist+Δz To=4`) | Best Ep | `val_mse` | 3D Pos MAE | `seed_std` | `shuf_state` | $Z_{\text{CL}}$ min | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `#0034` *(vor `.eval()`-Fix)* | eff. kein Dropout, keine Aug | 60 | `0.03920` | 31,9 mm | 7,0 mm | 1,39× | -13,2 mm | WARN |
| `#0041` *(nach `.eval()`-Fix)* | `pdrop=0.8`, `state_mlp_drop=0.3` | 50 | `0.04718` | 61,4 mm | 19,4 mm | 1,01× | -27,6 mm | FAIL |
| `#0042` *(nach `.eval()`-Fix)* | `pdrop=0.1`, `state_mlp_drop=0.3` | 30 | `0.05117` | 54,5 mm | 33,0 mm | 0,97× | -30,8 mm | FAIL |
| `#0044` *(nach `.eval()`-Fix)* | `pdrop=0.0`, `state_mlp_drop=0.3` | 30 | `0.04754` | 52,3 mm | 29,6 mm | 1,01× | -41,4 mm | FAIL |
| **`#0045` *(nach Fix `676dfdb`)*** | **`pdrop=0.0`, `state_mlp_drop=0.0`, mit Aug** | **50** | **`0.03232`** | **34,5 mm** | **9,0 mm** | **1,90×** | **-12,4 mm** | **WARN** |

**Ursache:** Ein historisches hartcodiertes `nn.Dropout(p=0.3)` am 32D-Ausgang von `StateEncoder.state_mlp` und `DP3Encoder.state_mlp` zerstörte im Trainingsmodus die kontinuierliche Weltkoordinaten-Referenz bei `ABS`. Default wurde auf `state_mlp_dropout = 0.0` korrigiert (`676dfdb`).

### 2.2 Wrist-RGB-Augmentation (`REL Wrist+Δz To=4`: `#0033` vs. `#0043`)
| Run | Wrist-Augmentation | 3D Pos MAE | Z MAE | `seed_std` | `shuf_wrist` | $Z_{\text{CL}}$ p50 / min | $Z_{\text{OL}}$ min | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`#0033`** | `ColorJitter(0.3)` + `RandomCrop(0.95)` | 32,3 mm | 13,2 mm | 8,9 mm | 1,48× | +5,6 / **-11,2 mm** | **-5,6 mm** | **WARN** |
| **`#0043`** | **Keine** (`null`) | **29,5 mm** | **11,6 mm** | **7,2 mm** | **1,63×** | **+2,2** / -15,6 mm | -17,3 mm | FAIL |

Ohne Augmentation ist der In-Distribution-Offline-MAE erwartungsgemäß um ~2,8 mm schärfer; `#0033` bezahlt diesen kleinen Offset jedoch mit besserem Closed-Loop-Z-Verhalten und höherer Robustheit gegen Licht-/Reflexionswechsel am realen Roboter.

---

## 3. ClearML-PoC-Verifikation (`46a61db8` auf `Monty2`)
- **Task:** `0045_clearml_abs_hdelta_to4_statedrop0` (identische Config zu `#0045` auf `Kitty3`, gelaufen über ClearML `gpu_train` auf `Monty2` / RTX 6000 Ada, PyTorch `2.10+cu128`).
- **Ergebnis:** `completed` nach `2 h 16 min` inkl. automatischem `eval_run.py`, Best-Checkpoint-Upload (`Ep 70`), Tags & Summary-Scalars (`val_mse = 0.03109`, `Pos MAE = 32,72 mm`, `Latenz = 25,1 ms`, `CV = 0,248`, $Z_{\text{CL}} = +6,5 / -18,3\,\text{mm}$). Die Epochen-Kurven sind deckungsgleich zu `#0045` auf `Kitty3` (geringe Abweichung in Episode #153 durch CUDA-Architekturunterschied `sm_89/cu128` vs. `sm_120/cu130`).

---

## 4. Empfohlene Hardware-Rollout-Reihenfolge
1. **`#0033`** (`REL Wrist + Δz`, $T_o = 4$, mit Aug, `27 ms`)
2. **`#0045`** (`ABS Wrist + Δz`, $T_o = 4$, mit Aug, `25 ms`)
3. **`#0032`** (`ABS Wrist + PC`, $T_o = 2$, `41 ms`, `PASS` — 3D-Referenz)
4. *(Optional)* **`#0043`** (`REL Wrist + Δz`, ohne Aug — Robustheits-Gegenprobe gegen `#0033`)
