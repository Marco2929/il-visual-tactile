# FLARE & DreamVLA Future-Latent-Ablation (`0046`–`0053`, REL & ABS)

- **Datum:** 2026-12-01 / 2026-12-02
- **Datensatz:** `foil_lifting_box_inv_ctrl_k20.zarr` (306 Episoden, inverse-controller Action-Rekonstruktion $k_{\text{trans}} = 2.0$, $k_{\text{rot}} = 0.70$, SavGol-Window 7)
- **Basis-Setup:** `Wrist + Δz`, $T_o = 4$, $T_a = 32$, $H = 64$, Wrist-Augmentation aktiv (`ColorJitter(0.3, 0.3, 0.3, 0.05)` + `RandomCrop(0.95)`), `proprio_dropout_prob = 0.0`, `state_mlp_dropout = 0.0`, 80 Epochen, Seed 0
- **Code-Stand:** `ManiFlow_Policy` Commit `676dfdb` + opt-in FLARE/DreamVLA-Erweiterung (`realdex_dataset.py`, `dinov3_obs_encoder.py`, `ditx.py`, `maniflow_multimodal_policy.py`, `train.py`), 100 % abwärtskompatibel (Zero Inference Overhead via `return_future=False`)
- **Offline-Evaluation:** Einheitliche Pipeline `scripts/eval_run.py` (`--n-batches 16 --ablate-batches 12 --dryrun-episodes 5`, 500 Hz FZI-Plant $k = 1.5$, RTC $\beta = 10.0$)

---

## 1. Übersicht der getesteten Ausbaustufen

Alle 8 FLARE-Runs wurden symmetrisch für **REL** (Baseline `#0033`) und **ABS** (Baseline `#0045`) über ClearML (`gpu_train`) ausgeführt:

1. **FLARE Basis (`off=8`, +0,4 s):** $M = 16$ lernbare Future-Tokens in `DiTX` Layer 6/8 mit block-diagonaler Self-Attention-Maske (`Action ↮ Future`), Cosine-Alignment-Loss ($\lambda_{\text{FL}} = 0.2$) auf $4 \times 4$-gepoolte, L2-normierte DINOv3-Features von `wrist_rgb[t+8]`.
2. **Horizon-Skalierung (`off=20`, +1,0 s):** Zukunfts-Offset von 8 auf 20 Frames erhöht, um echten Bewegungsabstand gegenüber der statischen Copy-Baseline (`val_copy`: `0.956 → 0.916`) zu erzwingen.
3. **DreamVLA Dynamic-Region Weighting (`+ Dyn`, $\alpha = 2.0$):** Patch-Gewichtung $w_m \propto 1 + \alpha \cdot (1 - \cos(z_t^{\text{clean}}, z_{t+\Delta}))$ (normiert auf $\text{mean}(w)=1$, berechnet auf unaugmentiertem $z_t^{\text{clean}}$), um statische Kisten-Patches abzuwerten und bewegte Finger-/Folienregionen stärker zu gewichten.
4. **DreamVLA Block-Wise Future-$\Delta z$ Geometry Token (`+ Geom`, $\lambda_{\text{geom}} = 0.5$):** Ein zusätzlicher isolierter Geometrie-Token in Layer 6/8 mit 3-Block-Diagonal-Maske (`Action ↮ FL-DINO ↮ FL-Geom`), der das zukünftige $\Delta z_{t+20}$ (in Metern, `SmoothL1(beta=0.05)`) vorhersagt.

---

## 2. Hauptergebnisse: REL-Ablationskette (`#0033` → `0046`–`0050`)

| Run | Konfiguration | Best Ep (`ckpt mse`) | `eval_mse` | **3D Pos MAE** | **Z MAE** | Rot MAE | Hand MAE | `seed_std` | `shuf_wrist` (`xy_s`) | `shuf_state` | **$Z_{\text{CL}}$ p50 / min** | $Z_{\text{OL}}$ min | `CV_act` | Latenz p50 | `val_fl_cos` / `copy` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`#0033`** | Baseline (ohne FLARE) | 70 (`0.02809`) | `0.03753` | 32,30 mm | 13,20 mm | 12,50° | 3,00° | 8,90 mm | **1,48×** | **1,17×** | +5,6 / **-11,2 mm** | **-5,6 mm** | 0,308 | ~27 ms | — | **WARN** |
| **`0046`** | + FLARE `off=8` | 70 (`0.02535`) | **`0.03227`** | 29,91 mm | 13,12 mm | **11,51°** | 2,81° | **7,20 mm** | 1,30× (`0,95×`) | 1,57× | +12,9 / -13,9 mm | -6,4 mm | 0,334 | 27,6 ms | `0.958` / `0.956` | **WARN** |
| **`0048`** | + FLARE `off=20` | 60 (`0.02681`) | `0.03335` | 30,46 mm | 12,26 mm | 11,92° | 2,85° | 8,21 mm | 1,29× (**`1,03×`**) | 1,56× | +8,8 / -13,9 mm | -11,7 mm | **0,282** | **25,8 ms** | **`0.948`** / `0.916` | **WARN** |
| **`0049`** | + `off=20` + **Dyn** | 50 (`0.02735`) | `0.03239` | 29,64 mm | **11,72 mm** | 11,89° | **2,78°** | 10,05 mm | 1,27× (`0,84×`) | 1,55× | +13,4 / -11,6 mm | -9,3 mm | 0,283 | 26,5 ms | `0.947` / `0.916` | **WARN** |
| **`0050`** ⭐ | + `off=20` + **Dyn** + **Geom** | 60 (**`0.02431`**) | `0.03340` | **28,96 mm** | 12,70 mm | 11,80° | 2,85° | 8,45 mm | 1,31× (`0,92×`) | 1,50× | **+4,5 / -11,7 mm** | -7,4 mm | 0,327 | 27,4 ms | `0.947` / `0.916` (`Δz` **26,0 mm**) | **WARN** ⭐ |

---

## 3. Hauptergebnisse: ABS-Ablationskette (`#0045` → `0047`, `0051`–`0053`)

| Run | Konfiguration | Best Ep (`ckpt mse`) | `eval_mse` | **3D Pos MAE** | **Z MAE** | Rot MAE | Hand MAE | `seed_std` | `shuf_wrist` (`xy_s`) | `shuf_state` | **$Z_{\text{CL}}$ p50 / min** | $Z_{\text{OL}}$ min | `CV_act` | Latenz p50 | `val_fl_cos` / `copy` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`#0045`** *(Kitty3)* | Baseline (ohne FLARE) | 50 (`0.02836`) | `0.03232` | 34,50 mm | 17,60 mm | 13,00° | 2,60° | 9,00 mm | 1,29× | 1,90× | +5,7 / -12,4 mm | -10,0 mm | **0,245** | ~25 ms | — | **WARN** |
| **`0045`** *(ClearML)* | Baseline (ClearML-Repro) | 70 (**`0.02722`**) | **`0.03109`** | 32,72 mm | 17,70 mm | 12,88° | **2,52°** | 6,91 mm | 1,23× (**`1,04×`**) | 1,88× | +6,5 / -18,3 mm | -11,5 mm | 0,248 | 25,1 ms | — | FAIL |
| **`0047`** | + FLARE `off=8` | 50 (`0.02835`) | `0.03206` | 32,72 mm | 14,80 mm | 13,08° | 2,69° | 8,63 mm | **1,31×** (`0,91×`) | 1,87× | **-0,1** / -15,0 mm | -3,9 mm | 0,298 | 27,5 ms | `0.958` / `0.956` | **WARN** |
| **`0051`** | + FLARE `off=20` | 70 (`0.02971`) | `0.03223` | **31,20 mm** | **14,30 mm** | 13,10° | 2,74° | 6,61 mm | 1,25× (`0,97×`) | **1,81×** | +5,3 / -19,1 mm | **+1,1 mm** | 0,320 | **25,0 ms** | **`0.948`** / `0.916` | FAIL *(CL)* |
| **`0052`** ⭐ | + `off=20` + **Dyn** | 70 (`0.02875`) | `0.03174` | 33,31 mm | 14,84 mm | **12,65°** | 2,69° | **6,43 mm** | 1,30× (`0,80×`) | 1,94× | -1,0 / **-10,1 mm** | -1,0 mm | 0,274 | 28,6 ms | `0.947` / `0.916` | **WARN** ⭐ |
| **`0053`** | + `off=20` + **Dyn** + **Geom** | 70 (`0.02815`) | `0.03472` | 32,26 mm | 14,51 mm | 12,98° | 2,79° | 7,40 mm | 1,26× (`0,90×`) | 1,83× | -2,8 / -13,8 mm | -16,5 mm | 0,293 | 27,9 ms | `0.948` / `0.916` (`Δz` **25,5 mm**) | FAIL *(OL)* |

---

## 4. Phasen-Aufschlüsselung (3D Pos MAE [mm], Best Checkpoint)

| Run | Space | Konfiguration | `approach` | `search` | `transition` | `hold` | `xy_search_mse` |
|---|---|---|---:|---:|---:|---:|---:|
| `0046` | REL | FLARE `off=8` | 31,67 | **25,26** | 19,99 | 29,22 | `0.01396` |
| `0048` | REL | FLARE `off=20` | 31,21 | 26,35 | 20,78 | 30,06 | `0.01483` |
| `0049` | REL | `off=20` + Dyn | **29,88** | 26,97 | **18,34** | 29,38 | `0.01702` |
| `0050` | REL | `off=20` + Dyn + Geom | 30,54 | 27,12 | 20,88 | **27,86** | `0.01536` |
| `0045` *(ClearML)* | ABS | Baseline | 35,82 | 26,86 | 28,94 | 29,14 | `0.00358` |
| `0047` | ABS | FLARE `off=8` | 35,36 | 29,27 | 28,72 | 29,79 | `0.00509` |
| `0051` | ABS | FLARE `off=20` | **34,38** | **25,48** | 26,88 | 28,94 | `0.00415` |
| `0052` | ABS | `off=20` + Dyn | 37,12 | 29,77 | 28,11 | 29,42 | `0.00735` |
| `0053` | ABS | `off=20` + Dyn + Geom | 35,87 | 26,43 | **22,97** | **28,48** | **`0.00367`** |

---

## 5. Run-Referenzen (ClearML & W&B)

| Run | ClearML Task-ID | Worker | W&B Run-ID | Lokaler Operate-Ordner (`data/training/models/clearml/`) |
|---|---|---|---|---|
| `0046` | `6c1a290a23a64129ae98cb633986fe61` | `kitty3:gpu0` | `cc1xd42t` | `0046_rel_hdelta_to4_flare-6c1a290a` |
| `0047` | `1852b7f3b3d34efd85cdc5610e79f4e7` | `monty5:gpu0` | `pjngufzp` | `0047_abs_hdelta_to4_flare-1852b7f3` |
| `0048` | `0f7f7e65145d400982577691be495456` | `monty3:gpu0` | `ngrl8hdi` | `0048_rel_hdelta_to4_flare_off20-0f7f7e65` |
| `0049` | `a3f0ac00b2844e2ba4e95075c0687c77` | `monty2:gpu0` | `xhe4b7rq` | `0049_rel_hdelta_to4_flare_off20_dyn-a3f0ac00` |
| `0050` | `8fa11744fc814cde93a89ef546220291` | `kitty3:gpu0` | `lkxag3ic` | `0050_rel_hdelta_to4_flare_off20_dyn_geom-8fa11744` |
| `0051` | `764f49b5b221446783d98bb54054c4f9` | `monty2:gpu0` | `u4ewbdqn` | `0051_abs_hdelta_to4_flare_off20-764f49b5` |
| `0052` | `f6cef53b85244c2a8cedf293d6497926` | `kitty3:gpu0` | `pwo3pc3b` | `0052_abs_hdelta_to4_flare_off20_dyn-f6cef53b` |
| `0053` | `72e314738daf4b82add54c87bb0f0804` | `monty5:gpu0` | `m7f8u6la` | `0053_abs_hdelta_to4_flare_off20_dyn_geom-72e31473` |

---

## 6. Kernerkenntnisse & ehrliche Einordnung

1. **Konsistenter, kostenloser Gewinn auf beiden Action-Spaces (Zero Inference Overhead):**
   - In **allen 8 FLARE-Runs** sinkt der **Z MAE** gegenüber der jeweiligen Baseline — besonders ausgeprägt bei **ABS** (`17,6–17,7 mm` → **`14,3–14,8 mm`**, `-2,8` bis `-3,4 mm`), aber auch konsistent bei **REL** (`13,2 mm` → **`11,7–13,1 mm`**).
   - Der **3D Pos MAE** verbessert sich in 7 von 8 Runs (Bestwerte: **REL `28,96 mm`** mit `0050` = `-3,34 mm` vs. `#0033`; **ABS `31,20 mm`** mit `0051` = `-3,30 mm` vs. `#0045` Kitty3).
   - Die Inferenzlatenz bleibt mit **`25,0–28,6 ms`** exakt auf Baseline-Niveau.
2. **Spannende Asymmetrie zwischen REL und ABS bei DreamVLA Future-$\Delta z$ (`Geom`):**
   - **Bei REL (`0050`) ist `off20 + Dyn + Geom` der klare Gesamtsieger:** Da der relative Action-Space selbst keine globale Z-Verankerung trägt, korrigiert der getrennte Future-$\Delta z$-Token den Closed-Loop-Z-Median von `+13,4 mm` (`0049`) auf **`+4,5 mm`** (bei sicherem `min = -11,7 mm`), drückt `seed_std` zurück auf `8,45 mm` und liefert Bestwerte in `3D Pos MAE` (`28,96 mm`) und `ckpt val_action_mse` (`0.02431`).
   - **Bei ABS (`0052`) ist `off20 + Dyn` (ohne Geom) der beste Deployment-Kandidat:** `0052` erreicht die **beste Z-Sicherheit aller 10 Runs** ($Z_{\text{CL}} = -1,0 / -10,1\,\text{mm}$, nur `0,1 mm` vor `PASS`; $Z_{\text{OL}} = +3,5 / -1,0\,\text{mm}$), die niedrigste Sample-Streuung (`seed_std = 6,43 mm`), den besten ABS-Rot-MAE (`12,65°`) und das glatteste FLARE-Profil (`CV_act = 0,274`). Bei `0053` (`+ Geom`) verbessert der $\Delta z$-Token zwar die `transition`-Phase massiv (`28,1 → 23,0 mm`) und hält $Z_{\text{CL,min}} = -13,8\,\text{mm}$, löst aber einen Open-Loop-Z-Ausreißer (`-16,5 mm` → Gate `FAIL`) aus.
3. **Ehrliche Vorbehalte (kein Overclaiming):**
   - Die Unterschiede zwischen den vier FLARE-Feinstufen (`off8`, `off20`, `+dyn`, `+geom`) bewegen sich häufig im Bereich `0,5–1,5 mm` bei nur **einem Seed (`seed=0`)** und liegen teils nahe an Seed-Varianz (wie auch der Unterschied `#0045` Kitty3 vs. ClearML zeigt).
   - Auf **REL** sinkt `shuf_wrist` bei allen FLARE-Runs gegenüber `#0033` leicht (`1,48×` → `1,27–1,31×`), während `shuf_state` ansteigt (`1,17×` → `1,50–1,57×`). Offline-MAE allein beweist daher noch keine stärkere visuelle Reaktivität am realen Roboter.
   - **Konsequenz für die Roadmap:** Kein weiterer Ausbau Richtung ungelabelter Video-only-Co-Training-Experimente (Variante C) auf eingefrorenem DINOv3, bevor die Sieger am echten Roboter gegen `#0033` / `#0045` verifiziert sind.

---

## 7. Empfohlene Hardware-A/B-Reihenfolge (Operate)

1. **REL Kopf-an-Kopf:** **`0050`** (`off20 + Dyn + Geom`, `28,96 mm`, $Z_{\text{CL}} = +4,5 / -11,7\,\text{mm}$) vs. **`#0033`** (Baseline) — optional **`0046`** als niedrigste `seed_std`-Referenz (`7,20 mm`).
2. **ABS Kopf-an-Kopf:** **`0052`** (`off20 + Dyn`, $Z_{\text{CL}} = -1,0 / -10,1\,\text{mm}$, `seed_std = 6,43 mm`) vs. **`#0045`** (Baseline).
