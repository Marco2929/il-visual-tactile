# Progress Head Architektur-Analyse & RA-BC vs. IDQL

Zusammenfassung der Bewertung unserer aktuellen Progress-Estimation ([`ProgressHeadST`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/progress/progress_head_st.py) / `prg_0008_mt_sqrt_inv`) im Vergleich zu **SARM** (arXiv:2509.25358), **Behavior Graphs (`graph_stage`)** und aktuellen SOTA-VLMs – mit Fokus auf konkrete Architektur-Verbesserungen für den Progress Head und darauf, warum **RA-BC** im aktuellen Setup deutlich besser geeignet ist als **IDQL**.

---

## 1. Einordnung: Warum `ProgressHeadST` bereits ~80 % SARM ist

### Kurzbegriffe zum Kontext
- **SARM (*Stage-Aware Reward Modeling*, arXiv:2509.25358):** Löst das Problem naiver Zeit-Labels $p_t = t/(T-1)$ (die bei variablen Episodenlängen, Zögern und Retries versagen) über eine **Dual-Head-Video-Architektur** (diskrete Stage $k$ + kontinuierlicher Intra-Stage-Progress $\tau \in [0, 1]$) mit datensatzweiten Stage-Dauer-Priors $\bar{\alpha}_k$:
  $$p_t = \sum_{j < k} \bar{\alpha}_j + \bar{\alpha}_k \cdot \tau_t$$
  Darauf baut **RA-BC** (*Reward-Aligned Behavior Cloning*) auf, das schlechte oder rückläufige Demo-Chunks im Policy-Loss heruntergewichtet bzw. ausmaskiert.
- **Sticky DP Decoder (aus Behavior Graphs):** Eine Viterbi-Glättung über Cluster-Sequenzen pro Episode, die Label-Flackern (`A → B → A → B`) per Dynamischer Programmierung mit Wechselstrafe $\lambda$ unterdrückt:
  $$\min_{z_{1:T}} \sum_{t=1}^{T} \tilde{d}(x_t, \mu_{z_t}) + \lambda \sum_{t=2}^{T} \mathbf{1}[z_t \neq z_{t-1}]$$

### Vergleich unserer Implementation gegen Paper & SOTA

Unsere bestehende Pipeline ([`ProgressHeadST`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/progress/progress_head_st.py), [`train_progress_head.py`](../third_party/ManiFlow_Policy/ManiFlow/scripts/train_progress_head.py), [`processing/progress/`](../data/datasets/dataset_builder/processing/progress/__init__.py)) hat wesentliche Ideen von SARM bereits unabhängig umgesetzt:
- **Dual Multi-Task Heads** (`state_head` für 4 Phasen `APPROACH` / `PINCH_CONTACT` / `LIFT_SUCCESS` / `MISS_OR_LOST` + `readout` für kontinuierlichen Progress $[0, 1]$).
- **Räumlich-zeitliches Backbone** auf gefrorenen **DINOv3-Wrist-Patch-Tokens** (2D-SinCos-PE → Spatial Attention Pooling → 2-Layer Temporal Transformer über $K=4$ Frames).
- **Physikalisch geerdete Ground-Truth-Labels** statt naivem $t/(T-1)$ über Hand-Closure + EE-Höhe $z$ inkl. Retry-Segmentierung (`MISS_OR_LOST`) und konservativer/PCHIP-Kurve.
- **Echtzeit-Deployment** mit Token-Wiederverwendung aus der Policy und **99,48 % End-of-Run-Genauigkeit** (`prg_0008_mt_sqrt_inv`).

| Kriterium | Unser `ProgressHeadST` (`prg_0008`) | Behavior Graphs (`graph_stage`) | SARM (Task-spezifisch SOTA) | Zero-Shot VLMs (ROBOMETER-4B / TOPReward) |
|---|---|---|---|---|
| **Input** | DINOv3 Wrist-Patch-Tokens (4 Frames, ~0,8 s) | Policy-Embeddings (PC + Wrist + State + Plan) | Multi-View Video + Text-Subtasks | Rohes RGB-Video + Text-Prompt |
| **Label-Aufwand** | Mittel (Physik-Heuristik `closure`+$z$ pro Task) | Minimal (nur binäres `success`/`fail` pro Rollout) | Hoch (manuelle Subtask-Segmentierung) | Zero-Shot |
| **Echtzeit / Stop-Gate** | **Sehr stark** (~ms, kausal, erprobt) | Mittel (offline optimal; online Näherung nötig) | Gut (kausal) | Schwach (4B–8B VLM, Sekunden, 24 GB GPU) |
| **Slip-/Retry-Erkennung** | **Sehr gut** (`MISS_OR_LOST` + `sqrt_inv`) | Grob (Cluster-Rückfall, kein Micro-Slip-Reflex) | Sehr gut (inkl. Rewind-Augmentierung) | Mittel (schwach bei transparenter Folie) |
| **Transfer auf neue Tasks** | Schwach (neue Heuristik/Phasen nötig) | **Sehr stark** (unsupervised auf jedem Task) | Mittel (neue Subtask-Labels) | Sehr stark |
| **Nutzung im Policy-Training** | Bisher nur Runtime-Monitor / Stop-Gate | RA-BC-Gewichte eingebaut | Kern-Feature (**RA-BC**) | Offline-Filtering / RL |

---

## 2. Empfohlene Architektur-Änderungen für `ProgressHeadST`

Geordnet nach **Impact vs. Aufwand**:

### 1. SARM-gekoppelte Dual-Head-Ausgabe *(hoher Impact, geringer Aufwand)*
- **Ist-Zustand:** `readout` (Progress) und `state_head` (4 Phasen) lesen parallel aus demselben Latent `h_t` aus. Beide können sich theoretisch widersprechen (aktuell im Stop-Gate extern über `progress >= 0.75 AND state == LIFT_SUCCESS` abgefangen).
- **Empfehlung:** Datensatz-Priors $(b_k, \alpha_k)$ für die positiven Phasen (`APPROACH`, `PINCH_CONTACT`, `LIFT_SUCCESS`) definieren und `MISS_OR_LOST` fest auf $0$ legen. Statt eines ungebundenen Progress-Scalars sagt der zweite Head den **Intra-Stage-Progress** $\tau_{t,k} \in [0, 1]$ vorher; der Gesamt-Progress entsteht direkt aus den Stage-Wahrscheinlichkeiten $p(k \mid h_t) = \text{softmax}(\text{logits})$:
  $$\hat{p}_t = \sum_{k \in \{\text{App, Pinch, Lift}\}} p(k \mid h_t) \cdot \left(b_k + \alpha_k \, \tau_{t,k}\right)$$
- **Vorteil:** Garantiert strukturelle Konsistenz zwischen Phase und Fortschritt – wenn `MISS_OR_LOST` hochgeht, bricht $\hat{p}_t$ automatisch ein, und das Progress-Signal wird deutlich sauberer für RA-BC-Differenzen $p_{t+\Delta} - p_t$.

### 2. Multi-Scale / logarithmisches Zeitfenster *(hoher Impact, minimaler Aufwand, 0 ms Mehrkosten)*
- **Ist-Zustand:** $K = 4$ Frames mit festem Stride `4` (`[t, t-4, t-8, t-12]`) decken bei 15–20 Hz nur ~0,6–0,8 s ab. Bei langsamen Greif- oder Hover-Phasen sieht der Temporal Transformer nicht, ob der Arm seit 3 Sekunden feststeckt oder gerade erst ankam.
- **Empfehlung:** Gleiche Anzahl $K = 4$ Frames (also **keine zusätzliche Rechenzeit**), aber gestaffelter Horizont wie `[t, t-3, t-10, t-25]` (~0 s, -0,15 s, -0,5 s, -1,25 s) — kombiniert schnellen Micro-Slip-Reflex im Nahbereich mit echtem Phasenkontext über >1 s.

### 3. Multimodaler Kontext-Token (Propriozeption / EE-$\Delta z$ oder `dit_last_hidden`) *(mittlerer–hoher Impact)*
- **Ist-Zustand:** `ProgressHeadST` sieht ausschließlich DINOv3-Wrist-RGB. Bei transparenter Folie in direktem Kontakt kann reines Wrist-RGB allein mehrdeutig sein (z. B. leichter Lift vs. noch aufliegend).
- **Empfehlung:** Pro Zeitschritt einen leichten **Propriozeptions-Token** (relative EE-Höhe $\Delta z$ seit Episodenstart, vertikale Geschwindigkeit $\dot{z}$, Hand-Closure / Pinch-Width) über ein kleines MLP (`dim → hidden_dim`) an die gepoolten visuellen Frame-Tokens anhängen, bevor der Temporal Transformer läuft. Alternativ lässt sich für Offline-Bewertung/RA-BC auch das neue `dit_last_hidden` aus der Policy testen.
- **Wichtig:** Nur **relative** Höhen/Bewegungen ($\Delta z$, $\dot{z}$) einspeisen, keine absoluten $z$-Koordinaten — sonst overfittet der Head auf die Boxhöhe (`unten` / `mitte` / `oben`).

### 4. Rewind-Augmentierung & Einbezug echter Hardware-Rollout-Fails *(mittlerer Impact)*
- **Ist-Zustand:** `MISS_OR_LOST` ist in Teleop-Demos selten (weshalb `sqrt_inv` nötig war), und reine Demo-Daten enthalten viele typische Policy-Fehlermodi (z. B. langes Zögern über der Folie, langsames Abrutschen) kaum.
- **Empfehlung:**
  - **Synthetische Rewind-Sequenzen (wie in SARM):** Erfolgreiche Lift-Sequenzen zeitlich invertieren (`[t-12, t-8, t-4, t]` statt `[t, t-4, t-8, t-12]`), damit der Temporal Transformer explizit lernt, fallende/rutschende Bewegungen mit fallendem Progress zu verknüpfen.
  - **Rollout-Hard-Negatives:** Gelabelte Hardware-Fails aus `data/rollouts/runs/` (die bereits `wrist_bag` + `phases` enthalten) systematisch in das Progress-Training aufnehmen.

### 5. Task-Transfer-Strategie für neue Aufgaben
- Für `foil_lifting` ist die physikalisch geerdete Heuristik (`closure` + `z`) + `ProgressHeadST` dem Behavior-Graph-Progress überlegen.
- Für **neue Tasks ohne klares Closure/$z$-Signal** kann `behavior_graphs` (`graph_stage` auf `dit_last_hidden`) als **label-freier Generator** für erste Stage- und Progress-Labels dienen, auf denen anschließend wieder ein schneller `ProgressHeadST` (oder direkt RA-BC) trainiert wird.

---

## 3. Warum RA-BC aktuell besser geeignet ist als IDQL

Beide Verfahren adressieren das zentrale Problem von Vanilla Behavior Cloning (BC): Demos und HG-DAgger-Episoden enthalten Zögern, ungenaue Ansätze, Mikro-Rutscher und Retries, die Standard-BC alle mit Gewicht `1.0` mitlernt. Sie setzen aber an völlig unterschiedlichen Stellen an:

- **RA-BC (Reward-Aligned Behavior Cloning):** *Train-Time Loss Weighting* – der bestehende Flow-Matching-/Consistency-Loss von ManiFlow wird pro Action-Chunk mit $w_i \in [0, 1]$ aus dem Progress-Gewinn $r_i = p_{t+\Delta} - p_t$ gewichtet.
- **IDQL (Implicit Q-Learning + Diffusion/Flow Policy):** *Test-Time Action Reranking* – ManiFlow bleibt eine ungewichtete BC-Policy, sampelt aber bei Inference $N$ Kandidaten-Chunks (z. B. 16–32), und ein separat trainierter Offline-RL-Critic $Q_\theta(s, a)$ wählt den besten Chunk aus.

### Warum RA-BC für `il-visual-tactile` die klar bessere Wahl ist

1. **95 % der Infrastruktur existieren bereits:**  
   Mit `prg_0008_mt_sqrt_inv` und den Progress-Arrays im Zarr-Datensatz liegen zuverlässige, bereits validierte Progress-Kurven vor. In [`ManiFlowMultimodalPolicy.compute_loss()`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py) braucht RA-BC lediglich ein pro-Sample-Gewicht `sample_weight` vor dem `.mean()` (~25 Zeilen Code).
2. **Null Risiko & 0 ms Zusatzlatenz im 20-Hz-Deployment:**  
   Zur Laufzeit ändert sich **gar nichts**: identischer 10-Step-ODE-Rollout, identisches DRTC-Scheduling, volle Kompatibilität mit **RTC (Real-Time Chunking)**.
3. **Passt zur aktuellen Datenmenge (~200–500 Episoden):**  
   RA-BC braucht kein zusätzliches hochdimensionales RL-Netzwerk und funktioniert bereits auf bestehenden Teleop- + HG-DAgger-Daten. Gleichzeitig lassen sich sogar **gescheiterte Hardware-Rollouts** sauber verwerten (guter Approach: $w_i > 0$, vergeigter Grasp: $w_i = 0$).
4. **Bereinigt das echte Hauptproblem der Teleop-Daten:**  
   SenseGlove-Demos enthalten unvermeidlich kurze Zögerphasen und Nachgreifer. RA-BC schärft die multimodale Aktionsverteilung gezielt auf zügige, fortschrittsorientierte Bewegungen, ohne Episoden manuell zerschneiden zu müssen.

### Warum IDQL *aktuell* noch verfrüht / riskant ist

1. **Hoher Datenbedarf & Overfitting-Risiko für $Q_\theta(s, a)$:**  
   Ein Critic über `(PointCloud + Wrist-RGB + Propriozeption, 26-Step × 17/27-DoF Multi-Finger-Chunk)` benötigt **hunderte bis tausende** gemischte On-Policy-Rollouts (Erfolge **und** Fails aus ähnlichen Zuständen). Bei ~25–50 Hardware-Rollouts overfittet $Q(s, a)$ stark auf Störfaktoren (Beleuchtung, Startpose, Folienfalten) und wählt bei Inference instabile Out-of-Distribution-Chunks.
2. **Konflikt mit RTC (Real-Time Chunking):**  
   RTC klemmt den Prefix jedes neuen Chunks an den laufenden Chunk. Wenn ManiFlow $N$ Kandidaten für IDQL-Reranking sampelt, werden alle $N$ Samples am Anfang gleichgezogen – die nutzbare Diversität für die Critic-Auswahl schrumpft stark.
3. **Hoher Tuning-Aufwand (Offline-RL-Instabilität):**  
   Expectile $\tau$, Target-Networks, Q-Ensembles, Discounting und Reward-Skalierung erzeugen deutlich mehr Fehlermöglichkeiten als ein sauber gewichteter Flow-Matching-Loss.

### Direktvergleich

| Dimension | **RA-BC (empfohlen jetzt)** | **IDQL (empfohlen später)** |
|---|---|---|
| **Eingriffspunkt** | Trainings-Loss (`w_i * L_ManiFlow`) | Test-Time Reranking ($N$ Chunks via $Q_\theta$) |
| **Umsetzungsaufwand** | Sehr gering (~½ Tag) | Hoch (Critic-Training + Batch-Inference + RTC-Abstimmung) |
| **Benötigte Hardware-Rollouts** | Sofort nutzbar (Demos + wenig HG-DAgger) | Hunderte bis tausende gemischte Rollouts (Success + Fail) |
| **Latenz / RTC-Verträglichkeit** | 0 ms Extra-Latenz, 100 % RTC-kompatibel | Höhere GPU-Last, eingeschränkte Prefix-Diversität durch RTC |
| **Stärkster Nutzen** | Filtert Zögern, Rutscher & Fehlgriffe sauber raus | Langfristiges Trajectory-Stitching & aktive Strategiewahl |

---

## 4. Konkreter Umsetzungsplan für RA-BC in ManiFlow

1. **Chunk-Fortschritt berechnen:**  
   Für jeden Start-Index $t$ eines Trainings-Chunks (Horizont $\Delta \approx n_{\text{action\_steps}}$) die Fortschrittsdifferenz berechnen:
   $$r_t = p_{\min(t+\Delta,\, T-1)} - p_t$$
   *(entweder aus den geglätteten `prg_0008`-Vorhersagen oder den physikalischen Progress-Arrays im Zarr).*
2. **SARM-Soft-Clipping auf Gewichte $w_t \in [0, 1]$ (bereits als Referenz in `behavior_graphs/progress_estimation/estimation.py` vorhanden):**
   $$w_t = \begin{cases} 1.0 & r_t > \kappa \\ \text{clip}\!\left(\frac{r_t - (\mu - 2\sigma)}{4\sigma},\, 0,\, 1\right) & 0 \le r_t \le \kappa \\ w_{\text{neg}} & r_t < 0 \end{cases}$$
   mit Datensatz-Mittelwert $\mu$ und Standardabweichung $\sigma$ von $r_t$.
3. **Wichtige Schutzregel für Recoveries & HG-DAgger:**  
   - Reines $w_{\text{neg}} = 0.0$ kann bei Demos mit Retries auch hilfreiche Recovery-Bewegungen (*öffnen → neu ansetzen*) unterdrücken.
   - **Empfohlene Regel:** Menschliche **HG-DAgger-Interventionen** (`intervention.npy == 1`) immer auf $w_t = 1.0$ pinnen (Recovery-Kompetenz gezielt stärken!), und in der GPU-Queue eine kleine 2-Run-Ablation vergleichen: `Baseline (w=1)` vs. `RA-BC strict (w_neg=0.0)` vs. `RA-BC soft (w_neg=0.1)`.
4. **Wann IDQL später nachziehen:**  
   Sobald durch mehrere **Behavior-Graphs → HG-DAgger → Eval**-Flywheel-Runden ein großer Pool an geloggten Hardware-Rollouts (300–1000+ Episoden inkl. vieler Fails aus vergleichbaren Startzuständen) entstanden ist, kann ein leichter Critic auf Basis der geloggten `dit_last_hidden`-Embeddings + Action-Chunks sauber als nächster Schritt evaluiert werden.
