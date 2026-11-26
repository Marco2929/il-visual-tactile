# Behavior Graphs — Integration & Workflow

Integration von [Behavior Graphs](https://behavior-graphs.com/) ([`erikbr01/behavior_graphs`](https://github.com/erikbr01/behavior_graphs), arXiv:2611.00405) in den `il-visual-tactile` Rollout-, Deployment- und HG-DAgger-Workflow.

---

## 1. Erklärung zu Punkt 4: Statistische Policy-Vergleiche

In [`data/rollouts/tools/ab_decision.py`](../data/rollouts/tools/ab_decision.py) wird bereits die Frage gestellt: *„Wenn Modell A 7/23 Rollouts schafft (30 %) und Modell B 4/19 (21 %), ist A dann wirklich besser – oder ist das bei so wenigen Rollouts reiner Zufall?“*

**Was das bisherige `ab_decision.py` macht:**
- Vergleicht nur **genau 2** fest eingetragene Checkpoints (`foil_lifting_wrist_e40` vs. `foil_lifting_relative_e40`).
- Nutzt **Fisher's Exact Test** (etwas konservativer / weniger trennscharf bei kleinen Stichproben) und gibt Text im Terminal aus.

**Was `behavior_graphs` mitbringt** (`third_party/behavior_graphs/src/behavior_graphs/stats/policy_comparison.py`, plus fertige **Policy Comparison**-Seite im Streamlit-Viewer):
1. **Vergleich von $N$ Checkpoints gleichzeitig** (z. B. Baseline vs. Relative vs. HG-DAgger-Runde 1 vs. Runde 2).
2. **Trennschärferer Test (Mirrored Barnard Exact Test)** nach TRI-Standard – erkennt echte Verbesserungen bei kleiner Rollout-Zahl zuverlässiger als Fisher, ohne falsch-positive Ergebnisse zu produzieren.
3. **Mehrfachvergleichs-Korrektur (Holm-Bonferroni):** Wenn 4–5 Checkpoints gegeneinander verglichen werden, schützt das davor, dass zufällig ein Paar „signifikant“ aussieht.
4. **Visuelle Darstellung statt missverständlicher Fehlerbalken:**
   - **Beta-Posterior Violins:** Zeigen für jeden Checkpoint die wahrscheinliche Erfolgsrate als Verteilung (bei wenigen Rollouts breit/unsicher, bei vielen schmal/sicher).
   - **Compact Letter Display (Buchstaben `a`, `b`, `c` über den Violins):** Zwei Checkpoints mit demselben Buchstaben sind statistisch *nicht* unterscheidbar; unterschiedliche Buchstaben bedeuten einen statistisch signifikanten Unterschied.

Die **Policy Comparison**-Seite ist im Streamlit-Viewer automatisch verfügbar, sobald mehrere Rollout-Gruppen exportiert wurden.

---

## 2. Umgesetzt & verifiziert (Punkte 1, 2 und 3)

### 2.1 Isolierte `behavior_graphs`-Umgebung + Rollout-Exporter
- **Venv eingerichtet:** `third_party/behavior_graphs/.venv` via `uv sync --extra viz --extra droid` + `zstandard` (sauber getrennt von ROS 2 / ManiFlow) und in [`.gitignore`](../.gitignore) eingetragen.
- **Exporter + Pipeline-Runner:** [`data/rollouts/tools/export_behavior_graph.py`](../data/rollouts/tools/export_behavior_graph.py)
  - Konvertiert `data/rollouts/runs/<group>/rollout_NNN/` ins kanonische `behavior_graphs`-Format unter `data/rollouts/behavior_graphs/rollouts/<group>/`:
    - `episodes/metadata.yaml` (Verdict, `success`, `failure_mode`, Conditions, Start-Position/Höhe/Folienlage)
    - `observations/state.npz` (33-dim: Arm-Joints + Hand-Joints + EE-Pose, LWW-ausgerichtet) & `actions.npz` (27-dim)
    - `policy_embeddings/<layer>.npz` (automatisch, sobald Online-Embeddings in `embeddings.npz` vorliegen)
    - `media/wrist/epXXXX_{success|failure}.mp4` (dekodiert `wrist_bag/*.mcap` direkt per `mcap` + `zstandard` → kompaktes H.264-MP4)
  - Mit `--build` wird direkt `behavior_graphs.pipeline.run` gestartet (`--feature-mode auto` wählt automatisch: `dit_last_hidden` → `dinov3_patch` → `state_action`).
- **End-to-End verifiziert auf `foil_lifting_relative_e40`:**
  - **23/23 Rollouts** (8 Success, 15 Fail, 4.842 Steps) + **23/23 Wrist-MP4s** exportiert und in ~13 s als Graph gebaut (`data/rollouts/behavior_graphs/runs/foil_lifting_relative_e40/state_action_k8_w5`).
  - Ergebnis im ersten Lauf (8 Cluster, Silhouette `0.385`, Prefix-Sharing `70.7 %`): Gemeinsamer Startknoten `6` verzweigt sich in den Erfolgspfad (`6 → 7 → 5 → Success`, Node-Values `+0.49` / `+0.71`) vs. die beiden Haupt-Fail-Pfade (`6 → 0 → 2 → Fail` mit 21,7 % und `6 → 1 → 3 → 4 → Fail` mit 13,3 %).

### 2.2 Online Policy-Embeddings aus ManiFlow `DiTX` (`deploy.py` & `deploy_relative.py` + `log_rollout.py`)
- [`third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx.py): `DiTX.forward(..., return_hidden=False)` gibt optional `dit_last_hidden` (mean-pooled Output des letzten `DiTXBlock` über den Action-Horizon) und `cond_context` (mean-pooled multimodaler Cross-Attention-Kontext aus PointCloud + Wrist-DINOv3) zurück. Standard bleibt `False` (100 % abwärtskompatibel).
- [`third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py): `sample_ode`, `conditional_sample` und `predict_action(..., return_embeddings=False)` fangen die Hidden-States im finalen ODE-Schritt ein (sowohl **mit** als auch **ohne RTC**) und hängen zusätzlich `state_cond` an.
- [`deploy.py`](../third_party/ManiFlow_Policy/ManiFlow/deploy.py) & [`deploy_relative.py`](../third_party/ManiFlow_Policy/ManiFlow/deploy_relative.py): Publishen die Embeddings automatisch **nach** `/predicted_action_chunk` auf `/policy_embedding` (`Float32MultiArray` mit benannten Dimensionen in `layout.dim`, abschaltbar über `--no-publish-embeddings`).
- [`data/rollouts/tools/log_rollout.py`](../data/rollouts/tools/log_rollout.py): Abonniert `/policy_embedding` und schreibt `embeddings.npz` (`dit_last_hidden`, `cond_context`, `state_cond`, `emb_t`, `emb_anchors`) pro Rollout mit.
- **Verifiziert in `ros2_dev`:** Unit-Tests für `DiTX(return_hidden=True)`, `sample_ode` (Plain + RTC, bit-identischer Action-Output) und ROS-2-Pack/Unpack-Roundtrip für `/policy_embedding` bestanden.

### 2.3 Integration ins Operate Cockpit & Standalone-Launcher
- **Standalone-Launcher:** [`scripts/behavior_graphs.sh`](../scripts/behavior_graphs.sh) startet den interaktiven Streamlit-Viewer auf `http://127.0.0.1:8793` gegen `data/rollouts/behavior_graphs`.
- **Operate Cockpit Backend & UI:**
  - [`ui/deploy/server.py`](../ui/deploy/server.py): Host-Prozess-Slots `bg_build` & `bg_viewer` sowie Endpoints `/api/behavior_graphs/status`, `/api/behavior_graphs/build`, `/api/behavior_graphs/viewer/start|stop`.
  - [`ui/deploy/web/src/components/BehaviorGraphsTab.tsx`](../ui/deploy/web/src/components/BehaviorGraphsTab.tsx) + [`App.tsx`](../ui/deploy/web/src/App.tsx) + [`types.ts`](../ui/deploy/web/src/types.ts): Neuer Tab **Behavior Graphs** (Rollout-Gruppe wählen, Feature-Quelle / $K$ / Window-Breite setzen, **Export & Build Graph** mit Live-Logs, Viewer starten und direkt im Cockpit oder im neuen Tab öffnen).
- **Doku ergänzt:** [`README.md`](../README.md).

---

## 3. Direkt ausprobieren

- **Im Operate Cockpit:** `./scripts/workbench.sh` → Tab **Behavior Graphs** → **Start Viewer (:8793)** (der Graph für `foil_lifting_relative_e40` ist bereits gebaut).
- **Direkt im Terminal:**
  ```bash
  ./scripts/behavior_graphs.sh
  ```
- **Weitere Rollout-Gruppe exportieren & bauen:**
  ```bash
  third_party/behavior_graphs/.venv/bin/python data/rollouts/tools/export_behavior_graph.py \
    --group foil_lifting_wrist_e40 --build --k 8
  ```
- **Optional (frozen DINOv3-Video-Features `dinov3_patch` / `state_dinov3` für alte Rollouts ohne DiTX-Embeddings, nutzt dasselbe `vit_small_patch16_dinov3.lvd1689m` wie ManiFlow):**
  ```bash
  uv pip install --python third_party/behavior_graphs/.venv/bin/python torch timm
  ```

---

## 4. Wofür wird `episodes/metadata.yaml` benutzt?

In `behavior_graphs` übernimmt `episodes/metadata.yaml` vier zentrale Aufgaben:

1. **Episoden-Grenzen (`index`, `length`) – Pflicht für die gesamte Pipeline:**
   Alle `.npz`-Dateien (`state.npz`, `actions.npz`, `policy_embeddings/<layer>.npz`) liegen als **ein flaches Array** `(total_steps, D)` über alle Rollouts hinweg auf der Platte. `metadata.yaml` definiert über `length`, wo jede Episode beginnt und endet — damit keine Sliding-Windows über Episoden-Grenzen hinweg gebildet werden, Transitionen korrekt gezählt werden und jeder Video-Clip (`epNNNN_*.mp4`) exakt zugeordnet wird.
2. **Endknoten, Node-Values & Policy-Comparison (`success: true | false | null`):**
   - Das **Clustering & UMAP selbst ist komplett unsupervised** (nutzt `success` *nicht*).
   - Erst beim Graph-Bau und bei der Auswertung bestimmt `success`, welche Episoden in den **Success-Knoten (`-4`)**, **Failure-Knoten (`-5`)** oder **Unknown (`-3`)** laufen.
   - Daraus werden die **Node-Values** (Erfolgswahrscheinlichkeit ab jedem Verhaltens-Knoten), die **Policy-Comparison-Statistiken** (liest *nur* `metadata.yaml`, ohne Features/Videos) und die **Progress Estimation** (fit auf Erfolgs-Episoden) berechnet.
3. **Pipeline-Cache-Invalidierung (`mtime` / Fingerprint):**
   `behavior_graphs` hasht `episodes/metadata.yaml` als Daten-Fingerabdruck. Sobald neue Rollouts exportiert oder Outcomes umgelabelt werden, invalidiert sich der Stage-Cache automatisch.
4. **Rückverfolgbarkeit & Kontext (`source` + Extra-Felder):**
   Alle zusätzlichen Felder (`rollout_name`, `verdict`, `failure_mode`, `conditions`, `start_position`, `start_height`, `part`, `foil_layer`, `checkpoint`) werden in `EpisodeInfo.extra` erhalten. Sie beeinflussen das Clustering nicht, erlauben aber jederzeit die Zuordnung von `ep0007` zurück zu `rollout_010` und nachgelagerte Analysen nach Bedingungen.

---

## 5. Wie funktioniert das Paper im Detail?

Das Paper (*„Behavior Graphs: Unsupervised Graph Structures for Interpreting Robot Deployment Data“*, Bauer et al., arXiv:2611.00405) verdichtet beliebig viele Policy-Rollouts in **einen einzigen interpretierbaren gerichteten Graphen** – vollständig **unsupervised** (ohne manuelle Subtask- oder Frame-Labels).

### 5.1 Die komplette Pipeline (Schritte 1 bis 4)

```text
Rollout-Embeddings e_t ─▶ [1] Sliding Windows ─▶ [2] UMAP-Reduktion ─▶ [3] k-Means Clustering
                                                                                │
                                                                                ▼
[4c] MRP Node-Values & Advantages ◀─ [4b] Collapse & Übergangsmatrix ◀─ [4a] Sticky-DP Smoothing
```

1. **Feature-Extraktion (Policy-Embeddings $e_t \in \mathbb{R}^d$):**
   Pro Policy-Schritt wird der interne latente Zustand der Policy abgegriffen (bei ManiFlow: `dit_last_hidden` aus dem letzten `DiTXBlock` oder `cond_context`; alternativ policy-frei über ein gefrorenes DINOv2/v3 2×2-Patch-Grid oder `state_action`). Policy-Embeddings funktionieren im Paper am besten ($F_1 = 0.226$ vs. $0.113$ für DINOv3), weil die Policy darin bereits genau die für ihre Aktionsplanung relevanten visuellen und kinematischen Aspekte komprimiert hat.
2. **Temporales Windowing (`SlidingWindow`):**
   Einzelne Frames sind verrauscht und enthalten keine Bewegungsrichtung. Pro Episode wird ein Sliding Window der Breite $W$ (z. B. $W=5$) mit Stride $S$ (z. B. $S=2$) über $e_t$ geschoben und gemittelt:
   $$\bar{e}_w = \frac{1}{W}\sum_{t \in w} e_t$$
   Windows überschreiten dabei niemals Episodengrenzen (geregelt durch `length` in `episodes/metadata.yaml`).
3. **Dimensionsreduktion & Unsupervised Clustering:**
   Die Window-Vektoren werden per **UMAP** (Standard: `n_neighbors=15`) in einen kompakten Raum projiziert und mit **k-Means** in $K$ Verhaltens-Cluster $c \in \{0, \dots, K-1\}$ gruppiert. Jeder Cluster repräsentiert ein wiederkehrendes semantisches Teilverhalten (z. B. *Annäherung*, *Pinch-Versuch*, *Anheben*, *Hover-Loop*). Optional benennt eine 2-Pass-VLM-Pipeline die Knoten automatisch anhand von Video-Kontaktbögen.
4. **Graph-Konstruktion, Sticky-Smoothing & Markov-Value-Schätzung (im Detail):**

   #### 4a) Temporale Glättung — Sticky DP Decoder (`smoothing.py`)
   An Clustergrenzen flackern rohe k-Means-Labels oft kurz hin und her (`A → B → A → B`), was den Graphen mit künstlichen Schleifen überlädt. Der **Sticky Decoder** löst pro Episode per Dynamischer Programmierung (Viterbi-artig) die global optimale Cluster-Folge $z_{1:T}$:
   $$\min_{z_{1:T}} \sum_{t=1}^{T} \tilde{d}(x_t, \mu_{z_t}) + \lambda \sum_{t=2}^{T} \mathbf{1}[z_t \neq z_{t-1}]$$
   - $\tilde{d}(x_t, \mu_c) = \frac{\|x_t - \mu_c\|^2}{\sigma}$ ist der normierte quadratische Abstand im **Clustering-Raum** (nach UMAP, nicht im Roh-Embedding-Raum) zum Zentroid $\mu_c$.
   - $\lambda$ (`sticky_lambda`, Standard `2.0`) ist eine konstante Wechselstrafe: kurze 1-Frame-Ausreißer lohnen keinen Wechsel; nur echte Verhaltensübergänge überwinden $\lambda$.

   #### 4b) Run-Length-Collapse & Empirische Übergangsmatrix (`core/graph.py`)
   - Aufeinanderfolgende identische Cluster innerhalb einer Episode werden zu **einem Besuch** zusammengefasst (z. B. `[6, 6, 6, 7, 7, 5, 5]` → `[6, 7, 5]`).
   - Jede Episode beginnt im künstlichen Startknoten `START (-2)`, durchläuft ihre komprimierte Sequenz und endet in `SUCCESS (-4)`, `FAILURE (-5)` oder `END (-3)` (aus `metadata.yaml`).
   - Jede gerichtete Kante $i \to j$ trägt die empirische Übergangswahrscheinlichkeit:
     $$P(i \to j) = \frac{N(i \to j)}{\sum_{j'} N(i \to j')}$$
   - Optional können Knoten mit Eingangs-/Ausgangsgrad 1 verschmolzen (`degree_one_prune`) und sehr seltene Kanten entfernt (`min_edge_count`) werden.

   #### 4c) Markov Reward Process (MRP) — Node-Values & Advantages (`values.py`)
   Der Graph wird näherungsweise als **Markov Reward Process** mit Diskontfaktor $\gamma = 0.99$ und terminalen Rewards $R(\text{SUCCESS}) = +1$, $R(\text{FAILURE}) = -1$, $R(\text{END}) = 0$ gelöst. Der Value-Vektor $V$ aller nicht-terminalen Knoten ergibt sich direkt als lineares Gleichungssystem:
   $$V = (I - \gamma P_{NN})^{-1} \, (\gamma \, b), \qquad b_i = \sum_{\tau \in \{\text{S}, \text{F}, \text{E}\}} P(i \to \tau)\, R(\tau)$$
   - **Node-Value $V(i) \in [-1, +1]$:** Zeigt auf einen Blick, ob die Policy in Verhalten $i$ noch auf Erfolgskurs ($V \gg 0$) oder in einer Fehler-Sackgasse ($V \ll 0$) ist.
   - **Segment-Advantage:** Für einen Übergang von Segment $i$ nach $j$ gilt $A(i \to j) = \gamma V(j) - V(i)$. Stark negative Advantages markieren exakt die **kritischen Verzweigungen**, an denen Rollouts scheitern — genau dort lohnt sich gezieltes Nachsammeln (z. B. über HG-DAgger).

   #### 4d) Statistische Policy-Vergleiche nach TRI (`stats/policy_comparison.py`)
   Wenn mehrere Policies bzw. Retraining-Runden (z. B. nach HG-DAgger) verglichen werden, modelliert das Repo jede Policy $m$ als Binomial-Stichprobe $(s_m \text{ Erfolge aus } n_m \text{ Rollouts})$:
   - **Beta-Posterior:** Mit Prior $\text{Beta}(\alpha_0, \beta_0)$ (Standard: Laplace $\text{Beta}(1, 1)$ oder Jeffreys $\text{Beta}(\tfrac{1}{2}, \tfrac{1}{2})$) lautet der Posterior geschlossen $\text{Beta}(\alpha_0 + s_m,\; \beta_0 + n_m - s_m)$. Daraus werden 95%-Credible-Intervals und die exakten Quantil-Violins gezeichnet (kein Zusammenbrechen der Fehlerbalken bei $0/n$ oder $n/n$).
   - **Mirrored Barnard Exact Test (unconditional):** Im Gegensatz zu Fisher's Exact Test werden die Gesamterfolge nicht künstlich als fix angenommen; der $p$-Wert wird über den unbekannten Störparameter $\pi \in [0, 1]$ maximiert. Jedes Paar wird mit zwei gespiegelten einseitigen Tests bei $\alpha$ geprüft (höhere Power bei kleinen $n$ als ein zweiseitiger Fisher-Test).
   - **FWER-Kontrolle (Holm-Bonferroni / Bonferroni):** Korrigiert über alle $\binom{M}{2}$ Paare ($p_{(k)} \le \frac{\alpha}{L - k + 1}$ bei Holm), sodass Mehrfachvergleiche keine Zufallstreffer als signifikant melden.
   - **Compact Letter Display (CLD, Piepho-Algorithmus):** Fasst die Signifikanzmatrix zu Buchstaben (`a`, `b`, `c`, absteigend nach Erfolgsrate) zusammen. Zwei Policies teilen sich genau dann einen Buchstaben, wenn sie statistisch **nicht** signifikant unterscheidbar sind.

---

### 5.2 Wie funktioniert Progress Estimation im Paper? (`progress_estimation/`)

#### Warum naive Zeit-Labels scheitern
Ein naives Fortschrittslabel $p_t = t / (T - 1)$ hängt nur vom **Frame-Index** ab, nicht vom **physischen Zustand**. Bei unterschiedlich langen Episoden (Zögern, Neuansetzen, unterschiedliche Startposen) erhält derselbe Roboterzustand Werte überall zwischen $0.2$ und $0.8$ – und gescheiterte Episoden laufen zeitlich trotzdem bis $1.0$. Ansätze wie **SARM** lösen das über manuelle Subtask-Segmentierung durch Menschen.

**Die Idee von Behavior Graphs:** Der Graph liefert die Subtask-Struktur und ihre typischen Dauer-Anteile **vollständig unsupervised** – allein aus den Policy-Embeddings und dem binären Episoden-Ergebnis (`success: true/false`).

Auf dem Train-Split (mindestens 2 erfolgreiche Episoden) wird einmal das `GraphBackbone` gefittet (`SlidingWindow → Standardisierung → k-Means → BehaviorGraph`). Daraus leitet das Paper zwei Schätzer ab (`progress_estimation/estimation.py`):

#### Methode A: `graph_stage` (Hauptmethode in Tabelle II des Papers)
1. **Subtask-Reihenfolge automatisch entdecken (nur auf erfolgreichen Episoden):**  
   Für jeden Cluster $c$, der in mindestens einer erfolgreichen Episode vorkommt, wird seine **mittlere normierte Auftrittszeit** über alle Erfolge berechnet:
   $$\bar{t}_c = \text{mean}_{\text{succ}}\!\left(\text{mean}\left\{\frac{t}{T-1} : z_t = c\right\}\right)$$
   Sortiert nach $\bar{t}_c$ ergibt sich die globale Stage-Reihenfolge $(c_{(1)}, c_{(2)}, \dots, c_{(m)})$.
2. **Dauer-Priors $\alpha_c$ (Span) & kumulative Basis-Offsets $b_c$:**  
   Für jeden erfolgreichen Cluster wird der mittlere Zeitanteil $\alpha_c$ in erfolgreichen Episoden bestimmt (normiert auf $\sum_c \alpha_c = 1$). Daraus erhält jeder Cluster sein festes Fortschrittsband $[b_c,\; b_c + \alpha_c]$ mit:
   $$b_{c_{(k)}} = \sum_{j < k} \alpha_{c_{(j)}}$$
   **Reine Failure-Cluster** (nie in einer erfolgreichen Episode besucht) liegen abseits des Erfolgspfads und erhalten automatisch $b_c = 0,\; \alpha_c = 0$ (Fortschritt = $0$).
3. **Vorhersage für eine neue (ungesehene) Episode:**  
   Die Policy-Embeddings der neuen Episode werden durch das gefittete `GraphBackbone` auf ihre Cluster-Sequenz $z_{1:T}$ abgebildet. Für jedes zusammenhängende Segment desselben Clusters $c$ der Länge $L$ (Positionen $i = 0, \dots, L-1$) steigt der Fortschritt linear über das Band von $c$:
   $$p_i = b_c + \alpha_c \cdot \frac{i + 0.5}{L}$$
   - **Rückschritte & Fails werden automatisch erkannt:** Rutscht die Policy von einer späten Stage (z. B. Lift, Band $[0.75, 1.0]$) zurück in Approach ($[0.0, 0.3]$) oder in einen Failure-Cluster ($0.0$), fällt der Progress sofort entsprechend ab – ganz ohne synthetische „Rewind“-Augmentierung.
   - **Nutzung für RA-BC / Online-RL:** Über Chunk-Fortschrittsdifferenzen $r_i = p_{i+\Delta} - p_i$ (mit SARM-Soft-Clipping, bei dem negative Deltas Gewicht `0` bekommen) entstehen direkt Trainingsgewichte für Reward-Weighted Behavior Cloning.
   - *(Online-Hinweis: Für Echtzeit-Streaming am Roboter, wo die künftige Segmentlänge $L$ noch unbekannt ist, nutzt man stattdessen den Band-Mittelpunkt $b_c + 0.5\,\alpha_c$ oder normiert über die erwartete Cluster-Dauer aus den Erfolgs-Episoden.)*

#### Methode B: `graph_absorb` (Absorptions-Wahrscheinlichkeit)
Alternativ löst `graph_absorb` das **undiskontierte** ($\gamma = 1$) Absorptions-Gleichungssystem auf der Übergangsmatrix:
$$q = (I - P_{NN})^{-1}\, b_{\text{succ}}, \qquad b_{\text{succ}}[i] = P(i \to \text{SUCCESS})$$
Damit ist $q(c) = P(\text{erreicht irgendwann SUCCESS} \mid \text{Cluster } c) \in [0, 1]$ (optional als Erwartungswert über Soft-Cluster-Wahrscheinlichkeiten). Weil $\gamma = 1$, trennt `graph_absorb` „hoffnungslos gescheitert“ ($q \approx 0$) von „noch am Anfang, aber auf gutem Weg“ — `graph_stage` ist als monotone Fortschrittskurve (`VOC`, `Kendall τ-b`, `MAE`) stärker, `graph_absorb` als Erfolgswahrscheinlichkeit (`AUROC`).

#### Vergleich zu VLMs (ROBOMETER-4B / TOPReward) und zu deinem `prg_0008`
- Im Paper schlägt `graph_stage` große Zero-Shot-VLMs (4B/8B Parameter auf RGB-Videos), weil es direkt die bereits auf den Task spezialisierten **Policy-Embeddings** nutzt – und dabei auf der **CPU in Sekunden** läuft statt Stunden auf einer 24-GB-GPU.
- **Im Kontext von `il-visual-tactile`:** Dein supervised trainierter DINOv3 Progress Head (`prg_0008_mt_sqrt_inv`, 99,48 % End-of-Run-Genauigkeit) bleibt für `foil_lifting` der Goldstandard. `graph_stage` ist die perfekte **label-freie** Alternative für **neue Tasks** (wo noch keine manuellen Phasen-/Progress-Labels existieren) oder als zweiter, embedding-basierter Sanity-Check / Failure-Detektor.

