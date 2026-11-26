# Verifikation & Analyse: RTC, `state + k`, FZI vs. MoveIt Servo & DAgger-Architektur

_Stand: 2026-11-26 — Reine Code-, Datensatz-, Rollout-Telemetry- und Simulationsanalyse (keine produktiven Änderungen, keine Trainings, keine Hardware)._

Auswertungsgrundlage:
- Reale Zarr-Datensätze: `foil_lifting_box.zarr`, `foil_lifting_box_recorded_action.zarr`, `foil_lifting_box_inv_ctrl.zarr` (306 Episoden, 54.752 Frames @ 20 Hz)
- Reale Hardware-Rollout-Logs: `0014_abs_wrist_pc_e30` (`rollout_000/001/004`), `0015_abs_wrist_pc_e70` (`rollout_000`), `0022_rel_wrist_pc_statehist_e50` (`rollout_000`), `foil_lifting_wrist_e40` (`rollout_000`), `foil_lifting_relative_e40` (`rollout_000/001`)
- Closed-Loop-Deployment-Simulation (exaktes `RTCProcessor.guide` + `ActionSchedule` + `ButterworthLowPass` + FZI-Streckenmodell)

---

## 1. Bestätigte Punkte

### 1.1 Nachlauf (Lag) des FZI-Controllers und Rücksprung an Chunk-Grenzen (Absolut & Relativ)
- **Struktureller FZI-Lag bestätigt:** Im realen Betrieb mit `src/cartesian_controllers_universal_robots/config/controller_manager.yaml` (Z. 194–231: `iterations: 10`, `pd_gains.trans_xyz.p: 2.0`, `rot_xyz.p: 0.5`, `error_scale: 1.0`, `ForwardDynamicsSolver` mit `m_current_velocities *= 0.9` in `src/cartesian_controllers/cartesian_controller_base/src/ForwardDynamicsSolver.cpp:95`) verhält sich der Arm wie ein Verzögerungsglied 1. Ordnung mit effektivem Gain $v / e \approx 1{,}38\text{–}1{,}54\,\text{s}^{-1}$ (Zeitkonstante $\tau \approx 0{,}67\,\text{s} \approx 13{,}3$ Steps bei 20 Hz).
  - Gemessen in realen `state + 1`-Rollouts:
    - `0014_abs_wrist_pc_e30` (`rollout_000/001/004`, absolut): Median-Lag `20.4–24.4 mm` (`p95: 36.7–39.8 mm`), Ist-/Soll-Geschwindigkeit `32.6–37.5 mm/s` vs. `82.0–94.6 mm/s` (Faktor `0.40x`).
    - `foil_lifting_relative_e40` (`rollout_000/001`, relativ): Median-Lag `16.4–17.8 mm`, Ist-/Soll-Geschwindigkeit `24.8–25.0 mm/s` vs. `84.1–95.8 mm/s` (Faktor `0.26–0.29x`).
- **Systematischer Rücksprung am Chunk-Wechsel bestätigt:** Sowohl bei absoluten als auch relativen `state + 1`-Modellen zieht der neue Chunk die Zielpose reproduzierbar zurück in Richtung der hinterherhinkenden Ist-Pose:
  - `0014_abs_state+1_r000` (42 bewegte Übergänge): **100,0 %** Rücksprung entgegen Bewegungsrichtung, Median **`-20.2 mm`** (`p25: -25.0 mm`); Vorlauf vor Ist-Pose fällt von **`+25.9 mm` auf `+4.3 mm`**; bei **81,0 %** der Übergänge bremst der Arm real ab (Median `-10.9 mm/s`, ca. −33 % Tempo).
  - `0014_abs_state+1_r001/r004`: **95,4 % / 91,7 %** Rücksprung, Median **`-18.9 / -18.3 mm`**, Abbremsen in **75,0 % / 70,8 %** der Übergänge.
  - `foil_lifting_relative_e40/rollout_001` (relativ, 93 Übergänge): **96,8 %** Rücksprung, Median **`-19.1 mm`**; Vorlauf fällt von **`+20.5 mm` auf `+1.2 mm`**; Abbremsen in **81,3 %** der Übergänge (`-9.1 mm/s`, ca. −37 % Tempo).
  - Die Closed-Loop-Simulation reproduziert dieses Verhalten quantitativ (aktueller Code: Seam `-28.1 mm`, `CV_act = 0.25`; bei hohem Gain $k = 6{,}0\,\text{s}^{-1}$ analog MoveIt Servo fällt der Vorlauf auf `+1.4 mm` und `CV_act` steigt auf `0.31`, was das dort extremere Start-Stop erklärt).

### 1.2 Frequenzkette (mit einer wichtigen Ausnahme)
- **Konsistente 20 Hz / 500 Hz Kern-Frequenzen bestätigt:**
  - Datensatz-Extraktion & Builder: ZED 60 Hz mit `skip_factor = 3` → **20 Hz** (`data/recording/record_extractor/extract_episodes.py:129,476`, `data/datasets/configs/foil_lifting_wrist.yaml:19`).
  - Policy-Inference & Executor: `fps=20.0`, `control_hz=20.0` (`third_party/ManiFlow_Policy/ManiFlow/deploy.py:1083,1119`), `CONTROL_HZ = 20.0` (`src/il_main/il_main/control_ur_tesollo_cartesian.py:125`). Real gemessen auf `/target_frame`: exakt **20,00 Hz** (`dt p50 = 50.00 ms`, `p95 = 50.3 ms`).
  - FZI-Controller / UR-Driver: `update_rate: 500 Hz` (`/opt/ros/jazzy/share/ur_robot_driver/config/ur10e_update_rate.yaml`, real gemessen `/joint_states = 500.0 Hz`).
  - **Ausnahme:** `/action_buffer_status` wird nur mit **10 Hz** publiziert (`src/il_main/il_main/control_ur_tesollo_cartesian.py:240-241`), siehe Abschnitt 2.

### 1.3 Warum `recorded_action` (MoveIt Servo) glatt läuft, aber zu tief in den Boden eintaucht
- Statistische Auswertung über alle 306 Episoden (`foil_lifting_box.zarr` vs. `foil_lifting_box_recorded_action.zarr`, 54.752 Frames bei 20 Hz):
  - **Ist-Geschwindigkeit (`state`) in den Demos:** Median **`4.61 mm/Step` (`92.2 mm/s`)**, `p75 = 5.15 mm/Step` (`103.0 mm/s`), `p95 = 5.39 mm/Step` (`107.8 mm/s`) – ein scharfes Geschwindigkeitsplateau bei ~100 mm/s (Rotation Median `0.45 deg/Step`, `p95 = 1.10 deg/Step`).
  - **Abweichung von `recorded_action` (`/teleop/target_pose`) zu `state[t]`:** Median **`256.1 mm`** (`p95 = 537.3 mm`). Selbst gegen `state[t + 12]` (+600 ms) beträgt die Abweichung noch `203.3 mm` Median. Der effektive Vorlauf in den MoveIt-Servo-Daten beträgt **49–74 Steps (2,5–3,7 s)**, nicht 1–6 Steps.
  - **Phasenweise Z-Abweichung (`recorded_action.z - state.z`):**
    - Beim Absenken (`vz < -20 mm/s`): Median **`-209.0 mm`**, `p05 = -354.2 mm`.
    - Am tiefsten Punkt (`z <= z_min + 5 mm`): `p05 = -91.2 mm` (9,1 cm unter der realen Boden-/Folienhöhe).
  - **Erklärung beider Beobachtungen:** Bei MoveIt-Servo-Teleop hielt der Bediener den Vive-Tracker 20–35 cm unterhalb des langsam (~100 mm/s) nachziehenden Roboters und zog wieder hoch, bevor der Arm ankam. Auf dem FZI-Controller erzeugt ein Ziel 25–40 cm voraus zwar einen großen, nie kollabierenden Tracking-Fehler (im Rollout `0015_abs_recorded_r000` bleibt der Vorlauf selbst nach einem `-56.7 mm` Seam-Sprung bei `+380 mm` → keine spürbare Abbremsung, `speed_change p50 = 0.0 mm/s`), treibt den Arm aber ohne die 100-mm/s-MoveIt-Drosselung mit `dz(target - actual) = -70.7 mm` Median (`p05 = -89.9 mm`) in den Boden (`FK z_min = -112.3 mm` vs. `-70.9 mm` bei `0014`, Ergebnis: `fail / collision`).

### 1.4 `state + k`-Status & Getrenntes Logging
- **Aktueller `state + 1`-Bau bestätigt:** `data/datasets/dataset_builder/processing/actions.py` (Z. 102–105, `_shift_next` Z. 156–161) baut fest `action[t] = state[t+1]` und wiederholt am Episodenende `action[-1] = state[-1]`. Verifiziert in `foil_lifting_box.zarr`: `max |action[t] - state[t+1]| = 0.00000000`. Es gibt aktuell **keinen** `state + k`-Parameter ($k > 1$) im Dataloader (`realdex_dataset.py`, `relative_dataset.py`). Bei `RelativeRealDexDataset` werden `state` und `action` konsistent gegen `state[n_obs_steps - 1]` relativiert (`relative_dataset.py:130-145`).
- **Getrenntes Logging Ist-Pose vs. Zielpose größtenteils bestätigt (mit Lücke für Compliance):** `data/recording/record_utils/record.py:933-959` und `data/recording/record_extractor/extract_episodes.py:760-791` speichern gemessen `state.npy` (6 Arm-Gelenke → FK `ee_pose` + 20 Hand-Gelenke) und kommandiert `arm_action.npy` + `hand_action.npy` getrennt. In `record_dagger.py:207-217` wird im `POLICY`-Modus `/target_frame` (tatsächliche Controller-Zielpose nach Butterworth/Clamp) und im `TELEOP`-Modus `/teleop/target_pose` geloggt.

---

## 2. Widerlegte Annahmen, echte Bugs & Blindspots

### 2.1 Korrektur der Horizon-/Execution-Annahme & Widerlegte Stagnation
- **Tatsächliche Horizont-Parameter:** Alle aktiven Configs und trainierten Checkpoints (`third_party/ManiFlow_Policy/ManiFlow/maniflow/config/maniflow_multimodal_policy.yaml:10-12`, alle `.hydra/config.yaml` in `data/training/models/`) nutzen **`horizon: 64`, `n_action_steps: 32`, `n_obs_steps: 2` (bzw. `4`)** – nicht 32/16. Im Deployment (`deploy.py:1116-1121`) stehen `rtc_execution_horizon = 18` und `min_execution_horizon = 20`, sodass ein neuer Chunk bereits alle **8–10 Steps (~0,41–0,44 s)** eintrifft (gemessener Anchor-Stride Median `8`, nicht 16).
- **Keine Stagnation / kein Buffer-Leerlauf im Steady State:** In allen aktuellen Rollouts (`0014`, `0015`, `0022`, `hist_abs`) gibt es im Steady State (`t > 2 s`) **0 %** Buffer-Starvation (`depth min = 12–17`), **0** Lücken `> 70 ms` auf `/target_frame` und **0,0 %** doppelt gesendete Posen (`< 0.05 mm`). Lediglich ganz am Kaltstart (`t < 1 s`) treten 0–2 Starvation-Ticks auf (und ein einmaliger 1,1 s-Stall in `hist_rel_r001`).

### 2.2 Kritischer Bug #1: RTC schneidet `prev_leftover` am `rtc_delay` statt am realen `stride`
- **Code-Stelle:** `third_party/ManiFlow_Policy/ManiFlow/deploy.py:917-922` und `deploy_relative.py:1042-1054`:
  ```python
  prev_leftover = prev_action_pred[:, rtc_delay:, :]   # BUG: rtc_delay (~5-6) != stride (~8-12)!
  ```
- **Wirkung:** Zwischen zwei Inferenzen schreitet der Executor um `stride` Steps (real gemessen: Median `8`, bis `12–14`) voran, nicht um `rtc_delay` (gemessen: Median `5–6`). Dadurch startet `prev_leftover[0]` in **87,5–100,0 %** aller realen Chunks **2–4 Steps (100–200 ms) in der Vergangenheit** – RTC zieht den neuen Chunk aktiv **rückwärts in der Zeit**.
- **Beweis in der Simulation:** Der aktuelle RTC-Code (`seam = -28.1 mm`, `CV_act = 0.25`) performt kaum besser als **komplett ohne RTC** (`-28.4 mm`, `CV_act = 0.30`). Korrigiert man nur das Slicing auf den echten `stride` + exakten Anchor (ohne Retraining), halbiert sich der Seam-Rücksprung sofort (`-28.1 mm → -15.5 mm`, `CV_act: 0.25 → 0.15`).
- **Achtung bzgl. `ARM_MOTION_TODO.md`:** Das dort vorgeschlagene Senken von `min_execution_horizon` (`20 → 12`) erhöht den `stride` (~12 → 16) und **verschlimmert** mit dem aktuellen Bug das falsche RTC-Slicing sogar (`seam: -28.1 → -40.3 mm`, `CV_act: 0.25 → 0.35` in Simulation).

### 2.3 Kritischer Bug #2: Off-by-`(To-1)`-Versatz in RTC & `deploy_relative.py` (plus `RTC_MODE="off"` Default)
- `sample_ode` erzeugt `action_pred` ab `t - (To - 1)`, während `predict_action` erst ab `start = To - 1` ausliest (`maniflow_multimodal_policy.py:558-560`).
  - `RTCProcessor.guide` (`rtc_utils.py:126`) legt die harten Prefix-Gewichte `[0 : inference_delay]` ab Index `0` an – bei `To = 4` (z. B. `0029`) liegen 3 Steps des Prefix im verworfenen Vergangenheits-Fenster.
  - In `deploy_relative.py:1079-1083` wird `prev_action_abs` aus `action` (ab `To - 1`) statt aus `action_pred` (ab `0`) gecacht → zusätzlicher `To - 1`-Versatz bei `RTC_MODE=rebase`. Zudem steht `RTC_MODE` per Default auf **`"off"`** (`deploy_relative.py:153`), sodass Relative-Rollouts ohne explizites Env-Var komplett ohne RTC laufen.
  - Auch die RTC-Log-Metrik in `deploy.py:1003-1004` vergleicht `action_queue` (ab `To - 1`) mit `prev_leftover_np` (ab `0 + rtc_delay`) unaligned.

### 2.4 Kritischer Bug #3: 10-Hz-Anchor-Quantisierung & `delay_steps`-Inkonsequenz
- `deploy.py:983-994` liest `anchor_step = env.get_buffer_next_step()` aus dem 10-Hz-Topic `/action_buffer_status` (0–2 Steps veraltet; alle realen Strides sind gerade Zahlen `6, 8, 10, 12`) und schneidet `action_queue[delay_steps:]` mit dem konservativen `JacobsonKarels`-Oberschranken-Schätzer (`ceil((srtt + 1.5*rttvar)/0.05)` ≈ 5–6 Steps) statt mit den tatsächlich seit `obs`-Aufnahme verstrichenen Steps. Überschätzt `delay_steps` die reale Latenz, verschiebt sich der Chunk nach vorne; ist `obs` durch Kamera-/Sync-Latenz (30 ms Slop + PC-Verarbeitung) älter, verschiebt er sich nach hinten.

### 2.5 Kritischer Bug #4: DAgger-Filterung & Training verhindern Chunk-Crossing NICHT
- `data/recording/record_extractor/extract_episodes.py:668-672` entfernt `paused`-Frames per Default **in-place** ohne Episoden-Split → Frames vor und nach der Handover-Pause (`policy → teleop` / `teleop → policy`) werden direkt aneinandergeklebt.
- `data/datasets/dataset_builder/pipeline.py:135-165`:
  - Default `dagger.frame_filter: "all"` (`config.py:351`) behält `policy` und `teleop` als **eine** Episode.
  - `frame_filter: "intervention_only"` (`mask = intervention`) **klebt mehrere zeitlich getrennte Teleop-Interventionen nahtlos hintereinander** → künstliche Pose-Teleportationen zwischen Intervention #1 und #2 (besonders fatal bei `next_state`).
  - `frame_filter: "from_first_intervention"` lässt alle späteren `policy`-Segmente (und bei `--keep_paused` auch `paused`-Segmente) ungetrennt drin.
- `SequenceSampler` (`maniflow/common/sampler.py:8-47`) und die Datasets laden weder `intervention.npy` noch `control_mode.npy` und respektieren ausschließlich `meta/episode_ends`. Ein 64-Step-Trainings-Chunk wird also ungehindert über Modus-Wechsel und entfernte Pausen hinweg gezogen.

### 2.6 Controller-Configs, FZI-Teleop-Ursachen & Architektur-Blindspots
- **MoveIt Servo vs. FZI im Detail:**
  - **MoveIt Servo** (`src/moveit_ur_hand_config/config/ur_servo.yaml`): `command_in_type: "speed_units"` (`scale.linear/rotational` ist damit inaktiv), `system_latency_compensation: 0.02`, `low_latency_mode: true` (`publish_period: 0.004` wird ignoriert), `ButterworthFilterPlugin`, `low_pass_filter_coeff: 1.0`, Singularity-Dämpfung `17.0 / 30.0`, `joint_limit_margins: [0.1]*6`, **`check_collisions: false`**, Ausgang `/forward_position_controller/commands`.
  - **FZI `cartesian_motion_controller`** (`src/cartesian_controllers_universal_robots/config/controller_manager.yaml:175-231`): `500 Hz`, `ik_solver: "forward_dynamics"` (`link_mass: 0.1` Default), `error_scale: 1.0`, `iterations: 10`, `pd_gains: {trans_xyz: p=2.0, rot_xyz: p=0.5}` (kein `d`-Gain), **kein** Vel-/Acc-Limit im C++-Code, **kein** Eingangsfilter, einziger Clamp ist `max_distance = 1.0 m`, `max_angle = 1.0 rad` (`cartesian_motion_controller.cpp:152-155`).
  - **`hand_frame_control`** existiert auf dem `cartesian_motion_controller` **nicht** – der Parameter gehört ausschließlich zum `cartesian_force_controller` / `cartesian_compliance_controller` (`cartesian_force_controller.cpp:64`).
- **Tote Config-Referenz:** `src/il_main/launch/ur_tesollo_cartesian.launch.py:22-38` übergibt `controllers_file: .../il_main/config/cartesian_motion_controller.yaml` (in Commit `8acfd70` gelöscht; `robot.launch.py` deklariert das Argument gar nicht und lädt fest `cartesian_controllers_universal_robots/config/controller_manager.yaml`). Die früher darin enthaltenen `max_trans_vel: 0.05` etc. werden vom FZI-C++-Code ohnehin nicht unterstützt.
- **Warum FZI bei früheren Teleop-Tests aggressiv angesprungen ist:**
  - *Hinweis zur Prüfbarkeit:* Frühere FZI-Teleop-Experimente sind in der Git-Historie **nicht** dokumentiert (`teleop_ur_cartesian.py` wurde erst am 25.11.2026 angelegt; alte Teleop-Nodes nutzten MoveIt Servo).
  - *Im aktuellen Code klar belegte Gefahrenquellen:* Zwar initialisiert `CartesianMotionController::on_activate()` `m_target_frame = m_current_frame` (`cartesian_motion_controller.cpp:88-91`), aber (1) FZI hat kein Geschwindigkeits-/Beschleunigungslimit und beschleunigt auf jede Pose-Differenz bis 1,0 m voll durch (wie beim dokumentierten 523–665 mm Start-Lunge von `439 mm/s` / `13.336 mm/s²` vor Einführung der Approach-Ramp in `control_ur_tesollo_cartesian.py`); (2) `src/il_main/il_main/teleop_ur_cartesian.py:43-44` hat **keinen** Low-Pass-Filter, einen 5,0-m/s-Step-Clamp (`MAX_STEP_M = 0.05` @ 100 Hz) und **keinen** Rotations-Clamp; (3) **aktiver Topic-Konflikt:** Im Disabled-Zustand pinnen sowohl `teleop_ur_cartesian.py:205-206` (100 Hz) als auch `control_ur_tesollo_cartesian.py:546-553` (20 Hz) gleichzeitig direkt auf `/target_frame` – laufen beide Nodes parallel, bekämpfen sie sich.
- **DAgger Controller-Switch aktuell gar nicht lauffähig:** `record_dagger.py:62-63` will zwischen `cartesian_motion_controller` und `forward_position_controller` umschalten, aber `forward_position_controller` ist in `controller_manager.yaml` / `robot.launch.py:74-79` gar nicht definiert/gespawnt, und `ur_tesollo_cartesian.launch.py` startet kein MoveIt Servo. Ein dauerhaft aktiver FZI-Controller mit Topic-Multiplexer (inkl. Hand-Trajectory-Mux, Initial-TF-Sync und Teleop-Tiefpass/Slew-Rate-Limiter) ist damit **weniger aufwendig und sauberer** (`DAGGER_SKIP_CONTROLLER_SWITCH=1` existiert bereits in `record_dagger.py:66`).
- **Blindspot für späteren `cartesian_compliance_controller`:** Der UR10e-Handgelenks-F/T-Sensor (`/ft_sensor_wrench`, `robot.launch.py:61`) wird von `record.py` / `record_dagger.py` **nicht** geloggt – `force.npy` enthält nur die 30D-Tesollo-Fingerspitzen-Sensoren.
- **Bereits vorhandener Ansatz im Repo:** In `data/datasets/zarr_datasets/foil_lifting_box_inv_ctrl.zarr` (und Run `0031_abs_wrist_pc_inv_ctrl`) wurde bereits ein Inverse-Controller-Datensatz (`k_trans: 1.5`, `k_rot: 0.52`, `hand_action_source: recorded`) gebaut, der einen effektiven Vorlauf von `13.3` Steps (`61.6 mm` Median) nur auf den Arm anwendet.

---

## 3. Konkrete Risiken beim `state + k`-Ansatz & im Zusammenspiel mit RTC

1. **Corner-Cutting (zu frühes Umkehren über der Folie) statt Boden-Crash:**
   - Anders als `recorded_action` kann `state + k` zwar nie unter `z_min` kommandieren (da alle Punkte real besuchte Posen sind), schneidet aber die Umkehrkurve am tiefsten Punkt ab: Am Demo-Tiefpunkt `t_zmin` liegt `state[t_zmin + k].z` bereits wieder **`+2.3 mm` (`k=4`)**, **`+8.0 mm` (`k=8`, `p95 +14.1 mm`)** bzw. **`+16.2 mm` (`k=12`, `p95 +30.0 mm`)** höher. Auf der realen FZI-Strecke ($k_{\text{ctrl}} = 1{,}5\,\text{s}^{-1}$) über alle 306 Episoden führt reines `state + k` zu **`+16.0..+16.2 mm` zu hohem `z_min`** (`89.2 %` der Episoden `> +10 mm` über Demo-`z_min`), während `inv_ctrl (k_trans = 1.5)` das echte `z_min` auf **`+0.1 mm` Median (`p05 = -0.1 mm`, `p95 = +0.4 mm`, `0 %` Crash, `0 %` Corner-Cutting)** trifft.
2. **Hand-Arm-Desynchronisation bei uniformem `+k`:**
   - Der FZI-Arm hat $\tau_{\text{arm}} \approx 670\,\text{ms}$ (~13 Steps), die Tesollo-Hand (`JointTrajectory` 50 ms + 3 Hz Butterworth) nur ~100–150 ms (~2–3 Steps). Verschiebt man Arm **und** Hand gemeinsam um `+k` Steps, schließen sich die Finger bei `k = 4 / 8 / 12` bereits `100 / 300 / 500 ms` vor Ankunft des Arms (`hand_L2` am Umkehrpunkt schon `10.2 / 20.2 / 28.3 deg` verändert) – Risiko: Greifen in die Luft über der Folie.
3. **RTC-Kollisionen beim schnellen Gegentest (Auslese-Index um `+k` vorziehen auf `state + 1`-Modell):**
   - *Zeitachse bei Retraining:* Bei einem neu trainierten `state + k`-Modell vermischt RTC **nicht** unverschobene States mit verschobenen Actions (RTC guidet ausschließlich `prev_chunk` vs. `new_chunk`, beide im `state + k`-Raum; auch `rebase_leftover` in `deploy_relative.py` bleibt konsistent relativ zu `T_base = state[t]`), **sofern** die Bugs 2.2/2.3 behoben sind.
   - *Aber beim schnellen Auslese-Shift `action_queue[delay_steps + k:]` ohne Anpassung:*
     1. Das harte RTC-Prefix `[0 : rtc_delay]` liegt komplett im **verworfenen** Abschnitt `0..delay+k-1`, sodass der echte Übergangspunkt bei `delay + k` kaum noch RTC-Gewicht hat (Simulation `k = 4`: Seam `-16.0 mm` / `CV_act = 0.12` ohne vs. `-10.7 mm` / `CV_act = 0.08` mit mitverschobenem RTC-Fenster `rtc_delay + k`, `rtc_eh + k`).
     2. `action_queue` wird auf `n_action_steps = 32` gekürzt (`maniflow_multimodal_policy.py:558-560`), obwohl `action_pred` bereits 64 Steps enthält. Mit `delay_steps = 6` und `k >= 6` schrumpft der publizierte Chunk auf `<= 20 < horizon (26)` → `needs_refill` ist dauerhaft `True`, Buffer-Reserve fällt stark ab (`minD: 19 → 11` bei `k=8`, `7` bei `k=12`).
     3. Auch hier tritt die Hand-Arm-Desynchronisation auf, sofern der Shift `+k` nicht nur auf die Arm-Pose (`[:, :7]`), sondern auch auf die Hand (`[:, 7:]`) angewendet wird.
4. **Controller-Kopplung & Episoden-Ende:** Sowohl ein festes `k` als auch `inv_ctrl` kompensieren genau das aktuelle FZI-Tuning (`p = 2.0`, $k_{\text{ctrl}} \approx 1{,}5\,\text{s}^{-1}$). Bei späterem Gain-Tuning oder Wechsel auf `cartesian_compliance_controller` (mit deutlich anderem `p = 0.05` + `stiffness = 500`) stimmt der eingebackene Vorlauf nicht mehr. Zudem klemmt `state + k` die letzten `k` Frames einer Episode auf `state[-1]`.

---

## 4. Konkrete Empfehlung (1–2 gezielte nächste Experimente)

### Experiment 1 (Höchster Hebel, null Retraining, direkt testbar auf `0014` & `0022`): RTC- & Anchor-Bugfix + optionaler Arm-only-Lookahead-Gegentest
1. **Sauberes DRTC/RTC-Alignment in `deploy.py` & `deploy_relative.py` + 20 Hz Buffer-Status:**
   - `prev_leftover` mit dem **tatsächlichen `stride`** (`obs_cursor_now - prev_obs_cursor`) statt `rtc_delay` schneiden, `To - 1` beim Prefix-Gewicht (`rtc_delay + (To - 1)`) und in `deploy_relative.py` (`prev_action_abs` aus vollem `action_pred`, `RTC_MODE=rebase`) korrigieren, und `/action_buffer_status` auf 20 Hz setzen (oder `anchor = obs_cursor + actual_elapsed_steps` direkt bestimmen).
   - **Erwarteter Erkenntnisgewinn:** Isoliert auf dem realen `0014`-Checkpoint (`state + 1`), wie viel des Ruckelns reiner RTC-/Anchor-Bug war (Simulation prognostiziert Halbierung des Seam-Pullbacks `-28 → -15 mm` und −40 % `CV_act`) vs. reinem FZI-Lag.
2. **Direkter A/B-Gegentest auf demselben `0014`-Checkpoint (ebenfalls ohne Retraining):**
   - Auslese-Index **nur für die 7D-Arm-Pose** um `k = 4` (und ggf. `k = 6`, aus dem 64er `action_pred` gelesen, mit um `+k` angepasstem RTC-Fenster) vorziehen, während die **Hand-Pose unverschoben (`k = 0`)** bleibt.
   - **Erwarteter Erkenntnisgewinn:** Prüft in einem 10-Minuten-Test an der realen Zelle, ob moderater Arm-only-Lookahead (`k = 4..6`, ~18–27 mm zusätzlicher Vorlauf) das verbleibende Start-Stop eliminiert **ohne** Boden-Crash und **ohne** frühes Luft-Greifen der Finger – und liefert einen direkten Vergleich gegen das bereits antrainierte `0031_abs_wrist_pc_inv_ctrl`.

### Experiment 2 (Vor den ersten DAgger-Aufnahmen zwingend vorzuschalten): Einheitlicher FZI-DAgger-Pfad & saubere Segment-Trennung
- Statt `SwitchController` zu MoveIt Servo (aktuell ohnehin nicht konfiguriert) einen kleinen **Topic-Multiplexer** vor `/target_frame` (und vor `/dg5f_right/dg5f_right_controller/joint_trajectory`) schalten, bei dem `teleop_ur_cartesian.py` (ergänzt um einen 2nd-Order-Butterworth-Filter ~6–8 Hz + Slew-Rate-/Rotations-Clamp) und `control_ur_tesollo_cartesian.py` **nicht** mehr im Idle-Modus konkurrierend auf `/target_frame` schreiben, sondern der Mux in `PAUSED` sauber die Ist-Pose hält und beim Umschalten auf `tool0`-TF synct.
- Gleichzeitig vor dem ersten DAgger-Training die Datenpipeline (`extract_episodes.py` / `pipeline.py`) so umbauen, dass jeder Modus-Wechsel bzw. jede entfernte Pause eine eigene Episoden-Grenze in `meta/episode_ends` erzeugt (nie über Lücken oder Modus-Wechsel hinweg zusammenkleben) – und für den geplanten `cartesian_compliance_controller` direkt `/ft_sensor_wrench` in `record.py` / `record_dagger.py` mitloggen.
