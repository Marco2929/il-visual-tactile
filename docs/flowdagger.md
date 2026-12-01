# FlowDAgger — Human-in-the-Loop Adaptation im Latent-Noise-Raum

Einordnung und Konzept zur Nutzung von **FlowDAgger** (*„FlowDAgger: Human-in-the-Loop Adaptation of Generative Robot Policies in Latent Space“*, CoRL 2026 under review) auf unserem **`ManiFlow`-Stack** (`8-Layer DiTX`, `n_emb=384`, `horizon=64`, `n_action_steps=32`) zusammen mit unserer bestehenden **HG-DAgger**-Pipeline.

---

## 1. Kernidee

FlowDAgger nutzt exakt dasselbe **HG-DAgger-Sammelprotokoll** (Policy läuft → Mensch greift bei Fehlern per Teleop ein), ersetzt aber das anschließende Nachtrainieren der Policy-Gewichte durch **Steuerung im Noise-Raum**:

1. **Basis-Policy bleibt 100 % eingefroren:** Die Gewichte von `ManiFlow` (z. B. `#0033` oder `#0045`) werden nie verändert.
2. **Action Inversion:** Für jede menschliche Korrektur $(s, a^*)$ aus einem HG-DAgger-Eingriff wird der Start-Noise $w^*$ bestimmt, der unter der eingefrorenen `ManiFlow`-ODE genau diese Korrektur reproduziert ($\pi_{\text{base}}(s, w^*) \approx a^*$):
   - **Rückwärtsintegration** der ODE von $t = 1$ ($a^*$) nach $t = 0$ ($w_0$),
   - gefolgt von **lokalem Gradienten-Refinement** auf $w$ durch die Vorwärts-ODE:
     $$\min_{w}\; \|\text{ODE}_{\text{fwd}}(s, w) - a^*\|_2^2 + \beta \|w\|_2^2$$
3. **Training einer kleinen Latent-Noise-Policy $\pi_w(s)$:** Ein leichtes Netzwerk lernt per Regression auf den invertierten Paaren $(s, w^*)$, zu jeder Beobachtung den passenden Start-Noise vorzuschlagen.
4. **Deployment (`< 1 ms` Overhead):** In [`ManiFlowMultimodalPolicy.conditional_sample()`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py) ersetzt `x0 = pi_w(obs)` das zufällige `x0 = torch.randn(...)`.

---

## 2. Passung zur bestehenden `il-visual-tactile`-Infrastruktur

- **HG-DAgger-Aufnahme & Extraktion stehen bereits:**
  - [`record_dagger.py`](../data/recording/record_utils/record_dagger.py) + Operate Cockpit zeichnen `POLICY ⇄ PAUSED ⇄ TELEOP`-Eingriffe über Vive Tracker Btn 3 auf.
  - [`extract_episodes.py`](../data/recording/record_extractor/extract_episodes.py) filtert `PAUSED`-Übergänge automatisch heraus und exportiert `intervention.npy` und `control_mode.npy`.
- **Flow-Matching-ODE ist bereits vorhanden:**
  - [`ManiFlowMultimodalPolicy.sample_ode()`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py) integriert bereits eine 10-Step Euler-ODE von $t = 0$ (`x0`) nach $t = 1$ (`x1`).
- **100 % RTC-kompatibel:**
  - Im Gegensatz zu Test-Time-Reranking (z. B. IDQL) bleibt `rtc_processor.guide(...)` in `sample_ode()` unverändert aktiv — weiterhin nur ein einziger ODE-Durchlauf pro Chunk.
- **Direkte Anbindung an [Behavior Graphs](behavior_graphs.md):**
  - Rollouts fahren → kritischen Fail-Knoten im Behavior Graph identifizieren → 5–15 gezielte HG-DAgger-Korrekturen aufnehmen → FlowDAgger in wenigen Minuten fitten → sofort am Roboter verifizieren.

---

## 3. Offline-Anwendung im Nachhinein

FlowDAgger erfordert bei der Datenaufnahme keine Sonderbehandlung und lässt sich **vollständig offline auf bereits aufgenommenen HG-DAgger-Episoden** anwenden:

1. Extrahierte HG-DAgger-Episoden im selben Action-Space wie der Basis-Checkpoint laden (z. B. relativ 17D für `#0033` oder absolut 15D für `#0045`).
2. Action Inversion offline über alle `intervention == 1`-Segmente gegen den eingefrorenen Basis-Checkpoint ausführen.
3. $\pi_w(s)$ auf $(s, w^*)$ trainieren — ergänzt um einen kleinen Anteil Anker-Samples aus erfolgreichen `intervention == 0`-Segmenten, damit bereits funktionierende Zustände ungestört bleiben.
4. Optional für Runde 2: Mit `Basis + π_w` weiterrollen, verbleibende Restfehler erneut per HG-DAgger abfangen und nachinvertieren.

---

## 4. Vergleich: FlowDAgger vs. klassisches HG-DAgger (Weight-Retraining / SFT)

> **Abgrenzung:** *HG-DAgger* ist das Daten-Sammelprotokoll; *FlowDAgger* nutzt dieselben Daten, ändert aber die Adaptationsmethode (Noise-Steering statt Weight-Update).

| Kriterium | Klassisches HG-DAgger (SFT / Voll-Retraining) | **FlowDAgger (Latent-Noise-Steering)** |
|---|---|---|
| **Basis-Policy (`#0033`)** | Gewichte werden überschrieben / komplett neu trainiert | **100 % eingefroren** |
| **Catastrophic Forgetting** | Hoch bei SFT auf 5–20 Episoden (Paper: Held-out Tasks `0.96 → 0.02`, LoRA `0.30`); Voll-Retraining braucht heikles Oversampling gegen ~306 alte Demos | **Minimal** (`0.96 → 0.88`), gelernte Bewegungs-Priors bleiben erhalten |
| **Sample-Effizienz (5–20 Episoden)** | Mittel | **Sehr hoch** (Paper Hardware: Glassware `0.26 → 0.76` aus 5 Episoden, Toolbox `0.13 → 0.80` aus 10 Episoden) |
| **Labor-Turnaround** | ~2+ h Voll-Training + Zarr-Rebuild + Checkpoint-Sweep | **Wenige Minuten** (noch in derselben Labor-Session testbar) |
| **Aktionsglätte** | Action-Residual-DAgger (`a + Δa`) oft ruckelig/OOD | **Immer glatt & valid**, da jedes $w$ durch die eingefrorene `ManiFlow`-ODE läuft |
| **Modularität** | Eigener Voll-Checkpoint pro Variante | Winzige, tauschbare Noise-Adapter (z. B. `pi_w_heckleuchte.pt`, `pi_w_L3.pt`) |

---

## 5. Grenzen & `ManiFlow`-Spezifika bei der Umsetzung

1. **Support-Grenze (wann klassisches HG-DAgger trotzdem gewinnt):**
   - FlowDAgger kann nur Aktionen erzeugen, die unter dem eingefrorenen `ManiFlow` durch einen moderaten Noise-Vektor $w^*$ erreichbar sind.
   - *Stark bei:* Modus-Fehlern (zu frühes Schließen, leichter XY/Z-Offset, Zögern an Position `P2–P5`, Lage `L3` oder neuem Bauteil).
   - *Nicht ausreichend bei:* Komplett neuen Bewegungsabläufen oder Geometrien weit außerhalb der 306 Basis-Demos → hier bleibt klassisches HG-DAgger-Retraining (z. B. kombiniert mit [RA-BC](progress_head_and_rabc.md)) notwendig.
2. **Consistency vs. Flow in `ManiFlow`:**
   - `ManiFlow` trainiert 75 % Flow (`target_t = 0.0`) und 25 % Consistency (`target_t = dt`), nutzt beim Deployment in `sample_ode()` aber `target_t = dt`.
   - **Wichtig:** Reverse-Integration ($t = 1 \to 0$) mit `target_t = 0.0` (momentanes Vektorfeld) als Initialisierung $w_0$, danach **lokales Refinement durch die exakte Deployment-Vorwärts-ODE (`N = 10`, `target_t = dt`)**, damit Inversion und Deployment exakt zusammenpassen.
3. **Chunk-Dimension (`64 × 17 = 1088D`) & Overfitting-Schutz:**
   - Beim Inversions-Loss den tatsächlich ausgeführten Prefix (`:n_action_steps`) stärker gewichten als das Chunk-Ende.
   - $\pi_w(s)$ kompakt auf gepoolten `wrist_cond` + `state_cond` (mit starkem Weight Decay / Dropout) halten.

---

## 6. Empfohlener Einstieg („Test 0“ & Workflow)

1. **Machbarkeits-Check „Test 0“ (ohne Training von $\pi_w$):**
   - Nur die Action Inversion auf dem eingefrorenen `#0033` und einigen aufgenommenen HG-DAgger-Interventionen laufen lassen und direkt messen:
     - Rekonstruktionsfehler $\|\text{ODE}_{\text{fwd}}(s, w^*) - a^*\|$ im ausführbaren Prefix (Ziel: `< 5–10 mm`),
     - Norm $\|w^*\| / \sqrt{D}$ (nahe Prior $\approx 1.0$, kein extremes OOD-Noise).
   - Zeigt objektiv vorab, ob die Korrekturen im Support der Basis-Policy liegen.
2. **Praxis-Kombination im Labor:**
   - **Schnelle Runden (5–20 HG-DAgger-Episoden):** FlowDAgger für Minuten-Iterationen ohne Forgetting.
   - **Periodisches Backbone-Upgrade (50–100+ neue Episoden):** Alle gesammelten HG-DAgger-Episoden per klassischem Retraining (+ RA-BC) in einen neuen Basis-Checkpoint einbacken.
