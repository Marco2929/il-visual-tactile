# Experiment-Masterplan: Hypothesen & Versuchsdesign

Dieses Dokument dient als zentrales Planungsinstrument für alle Modell- und Architektur-Experimente.
Ausführliche numerische Auswertungen, Plots und Detailanalysen gehören nicht hierher, sondern werden in den entsprechenden Dokumenten unter **`investigations/`** gepflegt.

## 1. Roadmap der Experimente

```mermaid
flowchart TD
    Base["Baseline-Erkenntnis: Z-Achsen-Drift bei relativen Modellen, PC primär für Z genutzt"] --> Exp1["Exp 1: state_history (To=2)"]
    Base --> Exp2["Exp 2: Skalar-Höhe Δz statt Point Cloud"]
    Exp1 --> Exp3["Exp 3: Zeitfenster-Skalierung To=4 (133 ms)"]
    Exp2 --> Exp3
    Exp3 --> Rollout["Exp 5: Hardware-Rollouts (rollouts.md)"]
    ProgressInit["Fortschrittsschätzung v2_clean"] --> Exp4["Exp 4: Temporale Glättung Progress Head"]
    Exp4 --> Exp6["Exp 6: Multi-Task vs Cls vs Reg & Class Weighting"]
    Exp6 --> Rollout["Exp 5: Hardware-Rollouts (rollouts.md)"]
```

---

## 2. Spezifikation der Experimente

### Experiment 1: `state_history` ($T_o = 2$)

* **Hypothese:**
  In relativen Aktionsmodellen ist die aktuelle Pose zum Zeitpunkt $t$ per Definition die Einheits-Pose $(0, I)$. Wird die Historie abgeschnitten, sieht das Netzwerk für den Arm nur eine konstante Null-Bewegung. Die Bereitstellung der Historie ($t-1$ relativ zu $t$) stellt den Geschwindigkeits- und Richtungsvektor wieder her und stabilisiert die Trajektorienkonsistenz.
* **Isolierte Variablenänderung:**
  - `policy.state_history: true` (Einspeisung von $T_o \cdot D_{\text{state}}$ in DiTX statt nur des letzten Schritts $t$).
  - Alle Sensormodalitäten und Parameter bleiben unverändert.
* **Geplante Läufe (80 Epochen, Seed 0):**
  1. `0022_rel_wrist_pc_statehist` (Top-PC + Wrist-RGB)
  2. `0023_rel_wrist_only_statehist` (Wrist-RGB only)
  3. `0024_rel_wrist_front_statehist` (Wrist-RGB + Front-RGB)
* **Erfolgskriterien:**
  1. Statistische Reduktion der Vorhersagestreuung ($K=8$ Seeds) um mind. 20 %.
  2. Messbare Sensitivität auf `shuffle_state_hist` ($> 1.05\times$).
* **Ergebnis-Dokumentation:**
  Detaillierte Auswertung in [`investigations/height_modality/height_modality_and_progress_analysis.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/height_modality/height_modality_and_progress_analysis.md#11-validierungs-mse-und-modalitäts-sensitivität-auf-box_recorded_actionzarr).

---

### Experiment 2: `wrist_plus_scalar_z` (Skalare Höhenkonditionierung statt PointNet)

* **Hypothese:**
  Da die relative Policy die 1024-Punkte-Punktwolke der Top-Kamera fast ausschließlich für die vertikale Höhenachse nutzt, kann die Punktwolke vollständig durch einen kompakten 1D-Höhenskalar ersetzt werden. Dies spart massiv Rechenzeit (PointNet entfällt) und eliminiert Kalibrierungs-Ungenauigkeiten der Außenkamera.
* **Isolierte Variablenänderung:**
  - Punktwolke deaktiviert (`pc_conditioned: false`).
  - Erweiterung des State-Vektors um 1 Höhen-Skalar (17D $\to$ 18D relativ bzw. 15D $\to$ 16D absolut).
* **Vergleich zweier Höhen-Formulierungen:**
  - **Variante 2a (`height_delta`):** $\Delta z = z_{\text{EE}} - z_{\text{foil}}$ (relativer Höhenabstand zur Folienoberfläche; invariant gegen absolute Paletten- oder Tischhöhen).
  - **Variante 2b (`height_abs`):** $z_{\text{foil}}$ (absolute Folienhöhe im Welt-Frame; Gegenhypothese).
* **Geplante Läufe (80 Epochen, Seed 0):**
  1. `0025_rel_wrist_height_delta` (Relativ, $\Delta z$)
  2. `0026_rel_wrist_height_abs` (Relativ, $z_{\text{foil}}$)
  3. `0027_abs_wrist_height_delta` (Absolut, $\Delta z$)
  4. `0028_abs_wrist_height_abs` (Absolut, $z_{\text{foil}}$)
* **Erfolgskriterien:**
  1. $\Delta z$ erreicht oder unterbietet den Validierungs-MSE der Point-Cloud-Baselines.
  2. Hohe Sensitivität auf `shuffle_height` ($> 1.5\times$) gezielt in der `approach`-Phase.
* **Ergebnis-Dokumentation:**
  Detaillierte Auswertung in [`investigations/height_modality/height_modality_and_progress_analysis.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/height_modality/height_modality_and_progress_analysis.md#14-wesentliche-erkenntnisse).

---

### Experiment 3: `temporal_window_scaling` ($T_o = 2 \to T_o = 4$)

* **Hypothese:**
  Ein Rückblick von $T_o=2$ ($67\,\text{ms}$) ist bei 30 Hz zu kurz, um feine Geschwindigkeitsänderungen rauscharm zu erfassen. Eine Verdopplung des Beobachtungshorizonts auf $T_o=4$ ($133\,\text{ms}$) liefert eine stabilere Geschwindigkeitsbasis und glättet die Nahtstellen zwischen aufeinanderfolgenden Aktions-Chunks ($\Delta t = 8$).
* **Isolierte Variablenänderung:**
  - Beobachtungshorizont `n_obs_steps = 4` (statt 2) auf Basis der besten Architektur aus Exp 2 (`wrist + height_delta`).
  - $4 \times 192 = 768$ RGB-Tokens, $4 \times 32 = 128\,\text{dim}$ State-Input.
* **Geplante Läufe (80 Epochen, Seed 0):**
  1. `0029_rel_wrist_height_delta_to4` (Relativ, $\Delta z$, $T_o=4$)
  2. `0030_abs_wrist_height_delta_to4` (Absolut, $\Delta z$, $T_o=4$)
* **Erfolgskriterien:**
  1. Signifikante Reduktion des Chunk-Seam-Disagreements ($\Delta t = 8$).
  2. Anstieg der Sensitivität auf die Historie (`shuffle_state_hist` $> 1.2\times$).
* **Ergebnis-Dokumentation:**
  Detaillierte Auswertung in [`investigations/height_modality/height_modality_and_progress_analysis.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/height_modality/height_modality_and_progress_analysis.md#13-vorhersage-konsistenz-k8-rausch-seeds-bei-identischer-beobachtung--chunk-seam-delta-t--8).

---

### Experiment 4: Progress Head Temporale Glättung (`smooth_weight`, `delta_max`)

* **Hypothese:**
  Eine unregulierte Punktschätzung des Fortschritts neigt im Rollout zu Zitter-Ausschlägen und verfrühten Stop-Triggern. Ein asymmetrischer Straf-Term für sprunghafte Änderungen $\Delta y > \Delta_{\max}$ dämpft hochfrequentes Rauschen, ohne reale Fortschrittsanstiege zu verzögern.
* **Isolierte Variablenänderung:**
  - Verlustfunktion: $\mathcal{L} = \mathcal{L}_{\text{Huber}} + w_{\text{smooth}} \cdot \text{ReLU}(|\hat{y}_{t+1} - \hat{y}_t| - \Delta_{\max})^2$.
  - Systematische Variation von $w_{\text{smooth}} \in \{0.0, 0.05, 0.10\}$ und $\Delta_{\max} \in \{0.02, 0.03\}$.
* **Geplante Läufe (30 Epochen auf `progress_split_70_30.json`):**
  1. `prg_0001_baseline_v2_clean`: $w_{\text{smooth}} = 0.0, \Delta_{\max} = 0.03$ (Baseline ohne Glättung)
  2. `prg_0002_smooth_w005`: $w_{\text{smooth}} = 0.05, \Delta_{\max} = 0.03$ (Moderate Glättung)
  3. `prg_0003_smooth_w010`: $w_{\text{smooth}} = 0.10, \Delta_{\max} = 0.02$ (Strikte Glättung)
* **Erfolgskriterien:**
  1. $\text{Val-MAE} < 0.105$ (kein relevanter Genauigkeitsverlust gegenüber der Baseline).
  2. False-Positive-Rate bei der 90-%-Schwelle unter $2.0\,\%$.
  3. Stabile Konvergenz ohne vorzeitiges Trainings-Plateau.
* **Ergebnis-Dokumentation:**
  Detaillierte Auswertung in [`investigations/height_modality/height_modality_and_progress_analysis.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/height_modality/height_modality_and_progress_analysis.md#2-auswertung-der-progress-heads-prg_0001prg_0003).

---

### Experiment 6: Progress Head Architektur & Class-Weighting Ablation (`prg_0004`–`prg_0012`)

* **Hypothese:**
  Eine ungewichtete Multi-Task-Fortschrittsschätzung (`prg_0004`) leidet unter einem Gradientenkonflikt zwischen kontinuierlicher Regression (strebt monoton gegen 1.0) und kurzzeitigem Schlupf (Micro-Slips, die 7–10 Frames anhalten). Durch isolierte Architekturen (Classification-Only `prg_0005`, Regression-Only `prg_0006`) und gezielte Klassen-Gewichtungen (`inv_freq`, `sqrt_inv`, `prioritized`) kann der Micro-Slip-Recall vervielfacht werden, während die End-of-Run-Erkennung bei >99% stabilisiert wird.
* **Isolierte Variablenänderungen:**
  1. **Architektur:**
     - Multi-Task (`mt`): $\mathcal{L} = 1.0 \cdot \text{SmoothL1}(\hat{y}, y) + 1.0 \cdot \text{CE}(\hat{s}, s; w)$
     - Classification-Only (`cls`): $\mathcal{L} = 1.0 \cdot \text{CE}(\hat{s}, s; w)$
     - Regression-Only (`reg`): $\mathcal{L} = 1.0 \cdot \text{SmoothL1}(\hat{y}, y)$
  2. **Class-Weighting-Schemata:**
     - **Baseline (Unweighted):** $w = [1.0, 1.0, 1.0, 1.0]$ (`prg_0004`, `prg_0005`, `prg_0006`)
     - **Inverse Frequency (`inv_freq`):** $w = [0.62, 2.48, 0.84, 1.29]$ (`prg_0007`, `prg_0010`)
     - **Square-Root Inverse Frequency (`sqrt_inv`):** $w = [0.71, 1.43, 0.83, 1.03]$ (`prg_0008`, `prg_0011`)
     - **Mission-Prioritized (`prioritized`):** $w = [0.70, 1.50, 0.80, 2.20]$ (`prg_0009`, `prg_0012`)
* **Ergebnisse & Sieger (194 Val-Episoden, 67.939 Frames):**
  - **Definitiver Sieger für Deployment & Gating:** [`prg_0008_mt_sqrt_inv`](file:///home/mm/dev/il-visual-tactile/data/training/models/progress_heads/prg_0008_mt_sqrt_inv) mit **99,48% End-of-Run-Genauigkeit** (26/27 Rollouts, 167/167 Demos) und synchronem kontinuierlichem Progress $[0..1]$.
  - **Bester Micro-Slip-Reflex-Detektor:** [`prg_0011_cls_sqrt_inv`](file:///home/mm/dev/il-visual-tactile/data/training/models/progress_heads/prg_0011_cls_sqrt_inv) mit **43,05% Recall auf kurzen menschlichen Rutschern** ($8,7\times$ Steigerung gegenüber Multi-Task-Baseline).
* **Ergebnis-Dokumentation & Rerun-Tool:**
  - Ausführlicher Bericht: [`investigations/progress_head_ablation/progress_head_ablation_and_outcome_analysis.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/progress_head_ablation/progress_head_ablation_and_outcome_analysis.md).
  - Rerun-Visualisierung: `rerun data/outputs/rerun/test_demos_progress_ablation.rrd`.

---

### Experiment 7: 2 × 4 Modalitäts-Ablation auf Inverse-Controller-Daten (`inv_ctrl_k20`, $T_o = 4$)

* **Hypothese:**
  Auf den neu rekonstruierten Inverse-Controller-Daten (`foil_lifting_box_inv_ctrl_k20.zarr`, $k_{\text{trans}} = 2.0$, $k_{\text{rot}} = 0.70$) soll systematisch geprüft werden, ob `Wrist + Δz` bei $T_o = 4$ mit aktiver Wrist-Augmentation (`ColorJitter + RandomCrop`), `time_emb` und bereinigtem `state_mlp_dropout = 0.0` / `pdrop = 0.0` sowohl im relativen (`REL`) als auch im absoluten (`ABS`) Action-Space die PointCloud-, Front-RGB- und Wrist-only-Varianten in Genauigkeit und Closed-Loop-Z-Sicherheit schlägt.
* **Läufe (80 Epochen, Seed 0, `inv_ctrl_k20.zarr`, $T_o = 4$):**
  - `REL`: `#0033` (Wrist + $\Delta z$), `#0035` (Wrist + PC), `#0037` (Wrist + Front), `#0039` (Wrist only) — plus `#0043` (`REL` Wrist + $\Delta z$ ohne Wrist-Augmentation)
  - `ABS`: `#0045` (Wrist + $\Delta z$), `#0036` (Wrist + PC), `#0038` (Wrist + Front), `#0040` (Wrist only) — plus ClearML-PoC `46a61db8`
* **Kernergebnis:**
  - **`Wrist + Δz` (`#0033` REL & `#0045` ABS)** ist in **beiden** Action-Spaces die einzige Modalität ohne Floor-Overshoot-`FAIL` ($Z_{\text{CL,min}} = -11{,}2\,\text{mm}$ bzw. $-12{,}4\,\text{mm}$) bei `~25–27 ms` Inferenzlatenz.
* **Ergebnis-Dokumentation:**
  Vollständige Tabellen, A/B-Befunde (`state_mlp_dropout = 0.3 → 0.0`, Augmentation) und ClearML-PoC-Verifikation in [`investigations/modality_ablation/ablation_2x4_inv_ctrl_k20.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/modality_ablation/ablation_2x4_inv_ctrl_k20.md).

---

### Experiment 8: RTC-, Replanning- & Pose-Filter-Reaktivitäts-Ablation (`#0033` REL & `#0045` ABS)

* **Hypothese:**
  Durch häufigeres Replanning (`min_execution_horizon` `20 → 24/27/29`, `cooldown_epsilon` `2 → 1`) in Kombination mit proportional verkürztem/weicherem RTC (`rtc_execution_horizon` `18 → 10/6/4`, `max_guidance` `10 → 6/4/3`) sowie Pose-Filter-Variation (`5 Hz / 8 Hz / OFF`, bei unverändertem FZI-Controller und Hand-Filter) lassen sich Policy-Reaktivität und Closed-Loop-Z-Tracking verbessern, ohne Seam-Sprünge oder Instabilität auszulösen.
* **Ergebnisse (Open-Loop, Closed-Loop FZI-Plant & `+25 mm` Step-Perturbation auf 5 ungesehenen Val-Episoden):**
  - **`Mid-Reactive` (`min_eh=24, eps=2, rtc_eh=10, β=6.0`, `2.5 Hz`)** ist der klare Sweet-Spot für **beide** Policies (`Gate = PASS`): Bei **`#0045` ABS** steigt die Störungskorrektur von `7.2 mm` auf **`19.5 mm`** (`+170 %`, `0 mm` Floor-Overshoot); bei **`#0033` REL** sinkt das Closed-Loop Corner-Cutting von `+16.2 mm` auf **`+6.5 mm`** bei bestem `CV_act = 0.286`.
  - **Asymmetrie `REL` vs. `ABS`:** Bei `REL` führt zu häufiges Replanning (`≥ 4 Hz`) mit schwachem RTC (`eh ≤ 6` oder `RTC=off`) zu Re-Anchoring-Drag (`pb = -4.9 mm`, `dZ_ex` fällt auf `3.7 mm`); `RTC=off` verschlechtert in beiden Action-Spaces Seam (`9–29 mm`) und Stabilität.
  - **Pose-Filter:** `5.0 Hz` verschlechtert Reaktivität ohne Glätte-Gewinn; `8.0 Hz` bleibt sicherer Hardware-Default (`OFF` spart `~50 ms` und erhöht ABS-Korrektur auf `21.2 mm`).
* **Ergebnis-Dokumentation:**
  Vollständige Open-Loop-, Closed-Loop- und Perturbation-Tabellen in [`investigations/rtc_reactivity/rtc_reactivity_ablation_0033_0045.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/rtc_reactivity/rtc_reactivity_ablation_0033_0045.md).

---

### Experiment 9: FLARE & DreamVLA Future-Latent-Ablation (`0046`–`0053`, REL & ABS)

* **Hypothese:**
  Ein leichtgewichtiger, trainings-exklusiver Future-Latent-Aux-Loss im `DiTX` (Layer 6/8, block-diagonale Self-Attention-Maske, Zero Inference Overhead) auf $4 \times 4$-gepoolte DINOv3-Zukunftsfeatures (`wrist_rgb[t+Δ]`) verbessert 3D-/Z-Genauigkeit und Trajektorienstabilität gegenüber `#0033` (REL) und `#0045` (ABS). Eine schrittweise Erweiterung auf größeren Vorhersagehorizont (`offset=8 → 20`), DreamVLA Dynamic-Region Weighting ($\alpha = 2.0$) und einen isolierten Future-$\Delta z$-Geometrie-Token soll statischen Kisten-Hintergrund entkoppeln und die Z-Sicherheit weiter schärfen.
* **Isolierte Ausbaustufen (jeweils 80 Epochen, Seed 0, `inv_ctrl_k20.zarr`, `Wrist + Δz`, $T_o = 4$):**
  - `REL`: `0046` (`off=8`), `0048` (`off=20`), `0049` (`off=20 + Dyn`), `0050` (`off=20 + Dyn + Geom`)
  - `ABS`: `0047` (`off=8`), `0051` (`off=20`), `0052` (`off=20 + Dyn`), `0053` (`off=20 + Dyn + Geom`)
* **Kernergebnisse:**
  - **Konsistenter Z- & Positionsgewinn bei `0 ms` Inferenz-Overhead (`25–28,6 ms`):** Alle 8 FLARE-Runs senken `Z MAE` (ABS: `17,6 → 14,3–14,8 mm`; REL: `13,2 → 11,7–13,1 mm`), 7/8 senken `3D Pos MAE`.
  - **REL-Champion `0050` (`off=20 + Dyn + Geom`):** `3D Pos MAE = 28,96 mm` (`-3,34 mm` vs. `#0033`), `ckpt mse = 0.02431`, $Z_{\text{CL}} = +4,5 / -11,7\,\text{mm}$ (`WARN`).
  - **ABS-Champion `0052` (`off=20 + Dyn`):** Beste Z-Sicherheit aller 10 Runs ($Z_{\text{CL}} = -1,0 / -10,1\,\text{mm}$, $Z_{\text{OL,min}} = -1,0\,\text{mm}$), niedrigste Streuung (`seed_std = 6,43 mm`, `CV_act = 0,274`, `WARN`).
  - **Vorbehalt:** Feinstufen-Unterschiede liegen bei `seed=0` im Bereich `0,5–1,5 mm`, und `shuf_wrist` sinkt auf REL leicht (`1,48× → 1,27–1,31×`). Finale Validierung erfolgt im Hardware-A/B-Test (`0050` vs. `#0033`, `0052` vs. `#0045`); Variante C (Video-only-Co-Training) bleibt bis dahin zurückgestellt.
* **Ergebnis-Dokumentation:**
  Vollständige 2×5-Tabellen, Phasen-Breakdown, W&B-/ClearML-IDs und Analyse in [`investigations/flare_ablation/flare_dreamvla_ablation_2x5_inv_ctrl_k20.md`](file:///home/mm/dev/il-visual-tactile/data/rollouts/analysis/investigations/flare_ablation/flare_dreamvla_ablation_2x5_inv_ctrl_k20.md).




