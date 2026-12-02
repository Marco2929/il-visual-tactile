# Implicit World-Action Modeling (FLARE), Video-Prior & Perspektive Richtung WAM-TTT

Architektur-, Literatur- und Versuchsleitfaden zur Erweiterung des produktiven **`ManiFlow` (`8-Layer DiTX` + gefrorenes `DINOv3 ViT-S/16`)**-Stacks um einen leichtgewichtigen **Future-Latent-Video-Prior (FLARE)** — mit dem Ziel, visuelles Grounding zu verbessern, aktionsfreie Videos & Failed Rollouts nutzbar zu machen, den Teleoperations-Aufwand zu reduzieren und langfristig den Weg Richtung **WAM-TTT** offenzuhalten.

---

## 1. Ausgangslage & Motivation in `il-visual-tactile`

### Aktueller Produktions-Stack (Champion `#0033`)
- **Architektur** ([`maniflow_multimodal_policy.yaml`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/config/maniflow_multimodal_policy.yaml), [`abl_rel_wrist_height_delta_to4.yaml`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/config/ablation/abl_rel_wrist_height_delta_to4.yaml)):
  - **Vision-Encoder:** Gefrorenes `DINOv3 ViT-S/16` (`vit_small_patch16_dinov3.lvd1689m`, ~21,6 M Parameter) auf `wrist_rgb` (`192×256` → `12×16 = 192` Patch-Tokens × `384`, $T_o = 4 \Rightarrow 768$ Tokens).
  - **Policy-Kern:** `8-Layer DiTX` (`n_emb = 384`, `n_head = 6`, `mlp_ratio = 4.0`, ~31 M trainierbare Parameter), relative EE-Aktionen (`17D`), `state_history = true` (`18D` inkl. 1D-Höhenskalar $\Delta z = z_{\text{EE}} - z_{\text{foil}}$), `horizon = 64`, `n_action_steps = 32`.
  - **Gesamt:** ~53 M Parameter, **~25–27 ms Inferenzlatenz** bei 20 Hz.
- **Zentrale Erkenntnis aus der 2×4-Ablation** ([`ablation_2x4_inv_ctrl_k20.md`](../data/rollouts/analysis/investigations/modality_ablation/ablation_2x4_inv_ctrl_k20.md)):
  - `Wrist + Δz` (`#0033` REL & `#0045` ABS) ist die einzige Modalität ohne Floor-Overshoot-`FAIL` ($Z_{\text{CL,min}} = -11{,}2\,\text{mm}$).
  - Das Bottleneck der Zelle ist **Millimeter-Präzision an transparenter PE-Folie** (3 Höhenstufen `unten`/`mitte`/`oben`, 3 Bauteile, 3 Folienlagen `L1`–`L3`, 20-DoF Tesollo DG5F).

### Warum wir bei `DINOv3 + 8-Layer DiTX` bleiben (statt 3B–6B WAM/VLA)
| Option | Größe / Latenz | Bewertung für unsere Zelle |
|---|---|---|
| **Flex-π / LDA-1B (5–6 B WAM)** | ~5–6 B / ~125–400 ms | Zu schwer für produktives 20-Hz-Deployment; bei ~300 Demos Overfitting-Risiko; verliert direkte Kontrolle über $\Delta z$ & relative EE-Posen. |
| **GR00T N1.5 / $\pi_0$ (~3 B VLA)** | ~3 B / ~50–80 ms | Nur sinnvoll, wenn der Fokus auf Multi-Task + Sprachsteuerung über viele neue Objektkategorien liegt. Hoher Integrationsaufwand. |
| **SmolVLA (~450 M)** | ~450 M / ~25–35 ms | Fast rein auf 6–7-DoF-Parallelgreifern vortrainiert — wenig Prior für 20-DoF-Foliengreifen. |
| **V-JEPA 2 vor `DiTX`** | ~300 M–1 B / ~40–60 ms | Interessante Alternative als raumzeitlicher Video-Encoder, aber schwerer und bei Wrist-Nahaufnahmen transparenter Folie oft räumlich unschärfer als DINOv3. |
| **`DINOv3 + 8-Layer DiTX` (aktuell)** | ~53 M (~31 M trainierbar) / **~27 ms** | **Sweet Spot** für 1–3 hochpräzise industrielle Tasks mit ~300–500 Episoden und voller Kontrolle über $\Delta z$, RTC und schnelle Ablationen. |

> **Wichtige Kapazitäts-Einordnung:** ~31 M trainierbare Parameter im `DiTX` sind für `foil_lifting` + einen **Future-Latent-Head auf eigenen Roboter-Videos/Fails** absolut ausreichend (nicht zu klein!). Die Grenze liegt erst beim **One-Shot-Transfer aus fremden Menschenvideos**, weil dafür nicht primär mehr Parameter, sondern massives Multi-Embodiment-Pretraining fehlt.

---

## 2. Begriffs- und Literatur-Einordnung

### Taxonomie: JEPA vs. FD-Head vs. FLARE vs. WAM-TTT vs. RoboTTT

```text
JEPA (Prinzip: Zukunft im latenten Merkmalsraum statt Pixel vorhersagen)
 ├── Aktions-konditioniert  ──►  Latent Forward Dynamics (FD) Head   (z_t, s_t, a) ──► ẑ_{t+Δ}
 └── Aktions-frei (im DiT)  ──►  FLARE / Future-Latent (FL) Head     (z_t, s_t)    ──► ẑ_{t+Δ}
                                        │
                                        └── Basis-Signal L_vg für ──► WAM-TTT (Test-Time Fast Weights)
```

| Methode / Paper | Kernmechanismus | Braucht Aktionen $a$? | Nutzbar für *Failed Rollouts*? | Nutzbar für *aktionsfreie Videos*? | Latenz-Overhead (Deployment) |
|---|---|---|---|---|---|
| **JEPA** *(I-JEPA / V-JEPA)* | Maskierte/zukünftige Latent-Prediction; EMA-Target gegen Collapse | Nein | Ja (visuell) | Ja | 0 ms (Pretraining) |
| **Latent FD-Head** *(DINO-WM, V-JEPA 2-AC, PAD, MoVie)* | Sagt $\hat{z}_{t+\Delta}$ aus $(z_t, s_t, a_{t:t+\Delta})$ gegen frozen DINO/V-JEPA voraus | **Ja (zwingend)** | **Sehr gut** (kausal scharf) | **Nein** (MANO-Pseudo-Aktionen schaden!) | 0 ms (Head im Deploy aus) |
| **FLARE (FL-Head)** *(Zheng et al., NVIDIA, arXiv:2505.15659; GR00T N1.5)* | $M$ lernbare `[FUTURE]`-Tokens laufen im DiT parallel mit; Cosine-Alignment nach Layer 6/8 gegen frozen Future-Target | **Nein** | Ja (vorsichtig, ohne Aktion) | **Ja** (direktes Co-Training / Pretraining) | **0 ms** (bei asymmetrischer Maske) |
| **WAM-TTT** *(Feng et al., CoRL 2026, arXiv:2607.06988)* | Fast-Weight-TTT-Residual am Video-Experten eines WAM; 1-Step-SGD zur Testzeit auf $\mathcal{L}_{\text{vg}} + \lambda \mathcal{L}_{\text{KVM}}$ (danach frozen) | Nein (zur Testzeit) | Indirekt | Ja (**braucht aber gepaartes Meta-Training**) | Gering (1-Step vor Rollout) |
| **RoboTTT** *(Jiang et al., NVIDIA/Stanford, arXiv:2607.15275)* | Fast-Weight-TTT-Layer als laufendes Online-Arbeitsgedächtnis (bis 8k Steps, Truncated BPTT) | Maskierbar | Ja | Ja (erfordert Multi-Task-Sequenztraining) | Konstant pro Tick |

### Zentrale empirische Lehren aus der Literatur
1. **DINO-Latent schlägt Pixel-VAE deutlich** (*LDA-1B*, arXiv:2602.12215; *FLARE*, arXiv:2505.15659): Pixel-Rekonstruktion verschwendet Kapazität auf Hintergrund/Glanzreflexe; gefrorene DINO-Patch-Tokens liefern strukturierte Geometrie ohne Collapse.
2. **Kein monokulares Hand-Retargeting (Pseudo-Aktionen)** (*WAM-TTT* Anhang E.6): MediaPipe + MANO + Retargeter + Forward-Dynamics-Loss ließ die Performance über alle Embodiments hinweg um **−43,4 Punkte** einbrechen (selbst auf der 22-DoF-Sharpa-Hand −25,5 Punkte). Bestätigt direkt unser SenseGlove + Vive-Setup und spricht gegen Pseudo-Aktionen aus Handvideos.
3. **Gefahr von naivem Co-Training mit fremden Menschenvideos (`WAM-CoTrain`)** (*WAM-TTT* Tabelle C.1): Ungefiltertes Beimischen fremder GoPro-Videos in gemeinsame Policy-Gewichte verschlechterte sogar die In-Distribution-Leistung massiv (`50,2 % → 29,8 %`). Konsequenz für uns: **Erst roboter-nahe Videos testen** und bei menschlichen Videos **2-Stage (Pretraining → Finetuning)** bevorzugen.
4. **Teleop-Reduktion hat eine harte Untergrenze** (*WAM-TTT* Anhang E.4): Bei Budget 200 liefern `100 Teleop + 100 Human` (`74,1 %`) praktisch dasselbe wie `200 Teleop` (`73,7 %`) — Videos sparen also ~50 % Teleop. Im Extrem (`10 Teleop + 190 Human`) bricht es aber auf `51,4 %` ein. Ein solides Fundament (~50–100 echte Teleop-Demos) bleibt unverzichtbar.
5. **Warum WAM-TTT ein aktionsfreies $\mathcal{L}_{\text{vg}}$ (z. B. via FLARE) braucht:**
   In WAM-TTT Gleichung (7) optimiert der Test-Time-Update:
   $$\mathcal{L}_{\text{TTT}}(W) = \underbrace{\mathcal{L}_{\text{vg}}(u; W)}_{\text{aktionsfreie Videovorhersage}} + \lambda \sum_{\ell} \underbrace{\mathcal{L}_{\text{KVM}}^{(\ell)}(u; W)}_{\text{schichtlokaler Key-Value-Speicher}}$$
   Reines $\mathcal{L}_{\text{KVM}}$ wirkt zwar mathematisch wie lineare Cross-Attention (Anhang A), ist aber rein schichtlokal, kann ohne gepaartes Meta-Training nichts ausrichten (`w/o Meta Training`: 9 % / 0 % in Tabelle 3) und liefert im Training keinen Video-Prior. Erst $\mathcal{L}_{\text{vg}}$ koppelt **visuelle Zukunftsdynamik ↔ Motorik** schichtübergreifend im selben `DiTX` — und **FLARE** ist der leichteste Weg, genau dieses $\mathcal{L}_{\text{vg}}$ in `ManiFlow` einzubauen.

### Relevante Referenzen im Überblick
- **FLARE:** Zheng et al., *FLARE: Robot Learning with Implicit World Modeling*, arXiv:2505.15659 (2025).
- **WAM-TTT:** Feng, Han, Lyu et al., *WAM-TTT: Steering World-Action Models by Watching Human Play at Test Time*, CoRL 2026, arXiv:2607.06988.
- **LDA-1B:** Lyu et al., *LDA-1B: Scaling Latent Dynamics Action Model via Universal Embodied Data Ingestion*, arXiv:2602.12215 (2026).
- **RoboTTT:** Jiang et al., *RoboTTT: Context Scaling for Robot Policies*, arXiv:2607.15275 (2026).
- **DINO-WM:** Zhou et al., *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning* (2024).
- **PAD & MoVie (FD-basiertes Test-Time Training für kompakte Policies):** Hansen et al., *Self-Supervised Policy Adaptation during Deployment* (ICLR 2021); Yang, Ze & Xu, *MoVie: Visual Model-Based Policy Adaptation for View Generalization* (NeurIPS 2023).

---

## 3. FLARE im Detail & Übertragung auf `ManiFlow`

### Original-FLARE (arXiv:2505.15659, eingesetzt in GR00T N1.5)
1. **Target-Embedding $\phi(o_{t+H})$:** SigLIP-2 kodiert zukünftiges Bild (`256` Patches) + Text (`32` Tokens) → 4 Self-Attention-Layer → leichter **Q-Former** komprimiert in $M = 32$ kompakte Target-Tokens (stabilisiert per EMA / eingefrorenem Action-Aware-Encoder).
2. **Future-Tokens im DiT:** $M$ lernbare `[FUTURE]`-Tokens laufen parallel zu den Action-Tokens durch die DiT-Blöcke.
3. **Alignment-Loss in einer Zwischenschicht:** Nach Schicht $L$ werden die $M$ Future-Tokens über ein kleines MLP per Cosine-Loss an $\phi(o_{t+H})$ angeglichen:
   $$\mathcal{L} = \mathcal{L}_{\text{Flow-Matching}} + \lambda \cdot \mathcal{L}_{\text{align}}$$
4. **Wichtige Ablationsergebnisse aus FLARE:**
   - **Schichttiefe (auf 8-Layer-DiT):** **Layer 6 von 8** war optimal (~75 % des DiT profitieren vom Weltmodell-Druck; die letzten 2 Layer bleiben frei für feinmotorische Action-Ausgabe). Layer 4 war deutlich schlechter.
   - **Loss-Gewicht:** **$\lambda = 0.2$** als robuster Default.
   - **Ergebnis:** Bis zu **+26 %** auf Multi-Task-Sim-Benchmarks; ermöglicht Co-Training mit aktionsfreien Menschenvideos (`action_loss = 0`, nur $\mathcal{L}_{\text{align}}$).

### Unsere schlanke Übersetzung auf `ManiFlow`
- Kein SigLIP-2, kein Text-Encoder, kein Q-Former nötig: Unser bereits vorhandenes **eingefrorenes `DINOv3 ViT-S/16`** auf `wrist_rgb` (`12×16` Patches) → `AdaptiveAvgPool2d((4, 4))` liefert direkt **$M = 16$ räumlich geerdete Target-Tokens × `384`** — ideal für Folienfalten und Fingerspitzen.
- Damit wird `ManiFlow` zu einem **Implicit / Lightweight WAM** mit unveränderter **27 ms Inferenzlatenz**.

---

## 4. Konkrete Architektur-Spezifikation für `ManiFlow` (Bauplan)

> **Architektonischer Glücksfall in unserem bestehenden Code:**
> In [`ditx.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx.py#L467-L474) wird `state_cond` (inkl. $\Delta z$) **ausschließlich an `sample` (die Action-Tokens)** konkateniert, während `context_c` bei `#0033` (`pc_conditioned: false`) **reines `wrist_c`** ist ([`ditx.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx.py#L553-L558)). Dadurch können aktionsfreie Videos (ohne `state` und ohne `action`) ohne jeden Hack durch denselben visuellen Cross-Attention-Pfad (`DINOv3ObsEncoder → wrist_cond_emb → DiTXBlock[0..5]`) laufen!

### 4.1 Datenfluss & Tensor-Shapes

```mermaid
flowchart TD
    subgraph Enc["1. Visueller Encoder (DINOv3ObsEncoder)"]
        W["wrist_rgb: (B, 4, 3, 192, 256)"] --> D1["Frozen DINOv3 ViT-S/16"]
        D1 --> P1["Linear(384→384) + optional VisualAdapter<br/>+ cam_emb + grid_pe + time_emb"]
        P1 --> WC["wrist_c: (B, 768, 384)<br/>= context_c für Cross-Attention"]
    end

    subgraph Target["2. Zukunfts-Target (nur Training, no_grad)"]
        WF["wrist_rgb_future (t+Δ)<br/>(B, 1, 3, 192, 256)"] --> D2["Dasselbe Frozen DINOv3 (no_grad)"]
        D2 --> Pool["Reshape (12×16) → AvgPool2d (4×4)<br/>+ L2-Norm"]
        Pool --> ZT["z_target: (B, 16, 384)"]
    end

    subgraph DiTX["3. 8-Layer DiTX (n_emb=384, n_head=6)"]
        A["Action-Tokens x_a<br/>cat(sample, state_cond)<br/>(B, 64, 384)"] --> Cat["Concat entlang Seq-Achse<br/>x = (B, 80, 384)"]
        F["Lernbare Future-Tokens x_f<br/>(B, 16, 384) + 2D-SinCos-PE"] --> Cat
        Cat --> B05["DiTXBlock 0 .. 5 (6 Layer)<br/>Self-Attn (mit 80×80 Maske)<br/>+ Cross-Attn auf wrist_c"]
        WC -.->|"Cross-Attn (K, V)"| B05
        B05 --> Split{"Split nach Block 5 (Layer 6/8)"}
        Split -->|"Action-Stream (B, 64, 384)"| B67["DiTXBlock 6 .. 7 (2 Layer)<br/>+ Cross-Attn auf wrist_c"]
        WC -.->|"Cross-Attn (K, V)"| B67
        B67 --> FL["FinalLayer → v_pred (B, 64, 17)"]
        Split -->|"Future-Stream (B, 16, 384)"| Proj["fl_projector<br/>LN → Linear(384,384) → GELU → Linear(384,384)<br/>+ L2-Norm"]
        Proj --> ZP["z_pred: (B, 16, 384)"]
    end

    ZP --> LossFL["L_FL = (1 - cos) + α·SmoothL1<br/>(nur Training)"]
    ZT --> LossFL
    FL --> LossAct["L_Action = L_flow + L_ct<br/>(maskierbar für Video-only / RA-BC)"]
```

### 4.2 Änderungen pro Datei (1:1 auf die Codebasis gemappt)

#### 1. Dataloader: [`realdex_dataset.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/dataset/realdex_dataset.py#L225-L235) & [`relative_dataset.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/dataset/relative_dataset.py)
- Neues optionales Flag `fl_future_offset: int | None = None` (Startwert `8` → $+400\,\text{ms}$ bei 20 Hz; `None` = 100 % abwärtskompatibel).
- In `_sample_to_data`: `sample['wrist_rgb']` hat bereits Länge `horizon = 64`. Zusätzlich genau **einen** Zukunftsframe abgreifen:
  ```python
  t_fut = min(self.n_obs_steps - 1 + self.fl_future_offset, sample['wrist_rgb'].shape[0] - 1)
  obs_dict['wrist_rgb_future'] = sample['wrist_rgb'][t_fut:t_fut + 1]  # (1, 192, 256, 3) uint8
  ```
- **Wichtig (Normalizer-Guard):** `wrist_rgb_future` darf **nicht** durch `LinearNormalizer.normalize()` laufen (als `uint8` direkt an `DINOv3ObsEncoder` durchreichen, wie `wrist_rgb`).
- Optional für **Variante C** (Video-only-Episoden / Failed Rollouts): Flag `action_loss_mask` (`1.0` für Teleop-Demos, `0.0` für reine Video-Episoden).

#### 2. Vision-Encoder & Target: [`dinov3_obs_encoder.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/vision_2d/dinov3_obs_encoder.py)
- **Target-Methode `encode_future_target(img_future, grid=(4, 4))`:**
  - Läuft strikt unter `torch.no_grad()` durch das **eingefrorene** `DINOv3 ViT-S/16` (ohne `ColorJitter` / `RandomCrop` oder konsistent zum letzten Obs-Crop!).
  - Patch-Tokens `(B, 192, 384)` → `reshape(B, 12, 16, 384)` → `AdaptiveAvgPool2d((4, 4))` → `(B, 16, 384)` → `F.normalize(..., dim=-1)`.
  - Ebenso `z_t_pool` vom letzten beobachteten Frame `t` berechnen (für die **Copy-Baseline-Diagnose** und optional für Residual-Vorhersage).
- **DINOv3 einfrieren vs. Adapter vs. Auftauen:**
  - **Empfohlener Default:** `frozen = true` + optionaler leichter **Zero-Init-`VisualAdapter`** hinter `Linear(384, 384)`:
    `x = x + gate * Linear(192→384)(GELU(Linear(384→192)(LayerNorm(x))))` (`gate = 0.0` init).
  - **Falls DINOv3-Blöcke aufgetaut werden (`unfreeze_last_n_blocks: 1..2`, `lr = 1e-5`):** **Zwingende Regel:** `z_target` muss trotzdem aus einer **strikt eingefrorenen Kopie** (oder EMA-Teacher) kommen — niemals aus demselben trainierten Encoder, sonst sofortiger Representation Collapse!

#### 3. Diffusion Transformer: [`ditx.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx.py#L466-L588) & [`ditx_block.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx_block.py#L160-L202)
- **Neue Module im `DiTX` (per Config `use_future_latent: true`, Default `false`):**
  - `self.future_tokens = nn.Parameter(torch.randn(1, 16, n_emb) * 0.02)` + festes `2D-SinCos-PE` auf `(4, 4)`.
  - `self.fl_projector = nn.Sequential(nn.LayerNorm(n_emb), nn.Linear(n_emb, n_emb), nn.GELU(approximate="tanh"), nn.Linear(n_emb, n_emb))`.
  - `self.fl_layer_idx = 5` (Block-Index 5 = **Layer 6 von 8**, entsprechend FLARE-Ablation).
- **Die kritische Self-Attention-Maske (`80 × 80`) in `DiTXBlock`:**
  `DiTXBlock.forward` akzeptiert bereits `attn_mask=None` ([`ditx_block.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx_block.py#L160)).
  ```text
              Key: Action (0..63)    Key: Future (64..79)
  Query Act:        ERLAUBT             BLOCKIERT (-inf)   ← garantiert 0 ms Deploy-Overhead!
  Query Fut:     BLOCKIERT (-inf)*           ERLAUBT
  ```
  - **`Action → Future` blockiert:** Die Action-Tokens können sich im Training niemals auf `x_future` verlassen. Beim Deployment (`predict_action`) werden `future_tokens` komplett weggelassen → **mathematisch bit-identischer Output** und **0 ms Zusatzlatenz**.
  - **`Future → Action` blockiert (`*`):** Dadurch verhalten sich die Future-Tokens bei Teleop-Demos und bei aktionsfreien Videos (Variante C) **100 % identisch** (sie lesen in beiden Fällen rein über Cross-Attention aus `wrist_c`).
  - *(Alternative wie Original-FLARE: Bidirektionale Attention `Action ↔ Future` — dann müssen die 16 Future-Tokens auch in `predict_action()` mitlaufen, was ca. +1–2 ms kostet.)*
- **Die 3 Durchlauf-Modi:**
  1. **Teleop-Training:** `x = cat([x_action (64), x_future (16)], dim=1)` → Block `0..5` (mit Maske) → `h_fut = x[:, 64:]` → `z_pred`; `x[:, :64]` → Block `6..7` → `final_layer` → `v_pred`.
  2. **Video-only-Training (Variante C):** Nur `x = x_future (B, 16, 384)` → Block `0..5` (Cross-Attention auf `wrist_c`) → `h_fut` → `z_pred`. Kein `sample`, kein `state_cond`, keine Action-Tokens nötig!
  3. **Deployment (`predict_action`):** Unverändert nur `x_action (B, 64, 384)` durch Block `0..7`.

#### 4. Loss & Training: [`maniflow_multimodal_policy.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py#L957-L1077)
- **FL-Loss nur im Flow-Subbatch** (75 % des Batches) berechnen — nicht im Consistency-Subbatch (hält den EMA-Teacher sauber und spart Compute).
- **Loss-Funktion:**
  $$\mathcal{L}_{\text{FL}} = \frac{1}{16}\sum_{p=1}^{16}\Big[\big(1 - \cos(\hat{z}_{t+\Delta}^{(p)},\; z_{t+\Delta}^{(p)})\big) + \alpha\,\text{SmoothL1}(\hat{z}_{t+\Delta}^{(p)},\; z_{t+\Delta}^{(p)})\Big]$$
  Startwerte: `λ_FL = 0.2`, `α = 0.0` (reiner Cosine-Loss wie FLARE) oder `0.5`.
- **Optionaler Residual-Trick:** `z_pred = F.normalize(z_t_pool + fl_projector(h_fut), dim=-1)` — zwingt das Netz, gezielt die **Änderung $\Delta z$** vorherzusagen statt den statischen Kistenhintergrund zu kopieren.
- **Pflicht-Diagnose im Log (`loss_dict`):**
  - `loss_fl`, `fl_cos_sim` **und** `fl_copy_cos_sim = cos(z_t_pool, z_target)`.
  - Nur wenn `fl_cos_sim` klar über `fl_copy_cos_sim` liegt, lernt der Head echte Dynamik!
- **Optimizer-Guard:** In [`maniflow_multimodal_policy.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/policy/maniflow_multimodal_policy.py#L706-L715) stellt `assert not missing` sicher, dass alle Parameter im Optimizer landen — da `future_tokens` und `fl_projector` an `self.model` (`DiTX`) hängen, werden sie automatisch mit erfasst.

#### 5. Klassischer Fallstrick bei 2-Stage-Pretraining (`time_c` & `adaLN_modulation`)
- In [`ditx_block.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/diffusion/ditx_block.py#L170-L183) steuert `time_c` per `adaLN_modulation` alle Shifts/Scales/Gates.
- Wenn Video-only-Batches immer dasselbe konstante Dummy-`time_c` (`t=0, dt=0`) bekommen, ist das für **Joint Co-Training** unkritisch (weil Teleop-Batches `t ∈ [0, 1]` abdecken) — beim **2-Stage-Pretraining (Stage 1 nur Video)** trainiert `adaLN_modulation` sonst nur auf einem Punkt!
- **Saubere Lösung:** Bei Video-only-Batches entweder zufällige `(t, dt)` aus derselben Verteilung wie im Flow-Matching sampeln *(macht die Future-Vorhersage sogar invariant gegen `time_c`!)* oder in Stage 1 ein kleines eigenes `video_time_emb` verwenden und `adaLN` in Stage 2 normal freilassen.

---

## 5. Realistische Konfigurationen: Teleop + Videos

### Priorisierte Video-Quellen (nach Erfolgschance)
1. **Tier A — Machbarkeitsbeweis ohne Aufnahmeaufwand (Variante C auf bestehendem Zarr):**
   - `foil_lifting_box_inv_ctrl_k20.zarr` (306 Episoden) splitten: z. B. **50–75 Teleop-Demos** (mit Action-Loss) + die restlichen **~200 Episoden als Video-only** (`action_loss = 0`).
   - *Best-Case-Test:* Identische Kamera, identische Hand. Wenn Video-only hier nicht hilft, hilft es mit fremden Menschenvideos erst recht nicht.
2. **Tier B — Günstige eigene Roboter-Videos (Null Embodiment-Gap):**
   - **Failed Hardware-Rollouts** aus `data/rollouts/runs/` + schnelle, unperfekte Roboter-Bewegungen über neue Bauteile (z. B. Heckleuchte), neue Folienlagen oder Lichtwechsel.
3. **Tier C — Experimentell: Menschliche Hand mit Wrist-Kamera:**
   - Deutlich näher an der Gemini-Wrist-Cam als eine Kopf-GoPro, **aber** zwei reale Hürden:
     1. **Handgrößen-/Optik-Gap:** Die Tesollo DG5F ist deutlich größer/breiter als eine menschliche Hand und im unteren Bildrand sichtbar → heller/grauer Handschuh + ähnliche Handgelenks-Montage reduziert den Gap.
     2. **Skalen- & $\Delta z$-Shift:** Fehlendes $\Delta z$ ist bei reinem `L_FL` kein Problem (weil `context_c` nur `wrist_c` enthält!), aber die Greifdistanz weicht leicht ab.
   - **Regel für Tier C:** Erst starten, wenn Tier A (Variante C) positiv ausfällt — und **zwingend im 2-Stage-Regime** trainieren!

### Die zwei Trainings-Regime
| Parameter | **Regime 1: Sanftes Co-Training** *(Tier A & B)* | **Regime 2: 2-Stage Pretrain → Finetune** *(Pflicht für Tier C / Menschenvideos)* |
|---|---|---|
| **Ablauf** | Ein Lauf: pro Batch (`B = 64`) **75 % Teleop** (`48`) + **25 % Video-only** (`16`) | **Stage 1 (10–20k Steps):** Alle Videos (Mensch + Fails + Teleop) rein mit `L_FL`.<br>**Stage 2:** Normales `#0033`-Training auf $N$ Teleop-Demos (+ kleines `0.1 * L_FL`). |
| **Loss-Gewichte** | Teleop: `1.0 * L_Act + 0.2 * L_FL`<br>Video-only: `0.15 * L_FL` | Stage 1: `1.0 * L_FL`<br>Stage 2: `1.0 * L_Act + 0.1 * L_FL` |
| **Schutz gegen `WAM-CoTrain`-Schaden** | Niedriges `λ_vid` + kleine Video-Batch-Quote (25 %) | Maximaler Schutz: finale Gewichte werden am Ende nur auf echter Roboter-Optik & -Motorik feingetunt |

> **Wichtige Fair-Comparison-Regel bei reduziertem `max_train_episodes`:**
> Beim Vergleich `N = 75` vs. `N = 270` Teleop-Demos muss die **Gesamtzahl der Optimizer-Steps konstant** gehalten werden (also bei `N = 75` entsprechend mehr Epochen, z. B. ~250 statt 80 Epochen!). Sonst vergleicht man „zu kurz trainiert“ gegen „auskonvergiert“.

---

## 6. Evaluations- & Grounding-Protokoll (gegen `#0033`)

Bewusst ohne `behavior_graphs` und ohne `real2sim` — ausschließlich über unsere bewährte Offline- und Hardware-Pipeline.

### Schritt 1: Das Teleop-Reduktions-Experiment (Variante A vs. B vs. C)
Auf einem **festen Val-Split** (~30–40 Episoden; optional zusätzlich **LOPO** aus [`findings.md`](../third_party/ManiFlow_Policy/findings.md) §1) mit `max_train_episodes ∈ {75, 150, 270}`:

| Arm | Teleop-Demos (`L_Act` aktiv) | Zusatzdaten (`L_Act = 0`, nur `L_FL`) | Was dieser Vergleich beweist |
|---|---|---|---|
| **A: Baseline (`#0033`)** | $N$ Episoden | Keine | Referenz-Lernkurve ohne Video-Prior |
| **B: `#0033` + FLARE** | $N$ Episoden | Keine (`L_FL` nur auf denselben $N$) | Isolierter Gewinn durch den Aux-Loss allein (besseres Grounding / weniger Overfitting) |
| **C: `#0033` + Video-Prior** | $N$ Episoden | Restliche ~200 Episoden als Video-only (bzw. Fails / Hand-Videos) | **Kernbeweis:** Zieht `75 Teleop + 200 Video-only` Richtung `150–270 Teleop`? |

### Schritt 2: Offline-Metriken & Grounding-Prüfung (`scripts/eval_run.py`)
1. **Head-Sanity-Check:** `fl_cos_sim > fl_copy_cos_sim` auf Val-Episoden (sonst lernt der Head nur Kopieren).
2. **Genauigkeit & Z-Sicherheit** (wie in [`ablation_2x4_inv_ctrl_k20.md`](../data/rollouts/analysis/investigations/modality_ablation/ablation_2x4_inv_ctrl_k20.md)):
   - `3D Pos MAE`, `Z MAE`, `XY-Search MSE` (bei offener Hand), `Hand MAE`, `seed_std`.
   - `Z_CL_min > -15 mm` (darf kein Floor-Overshoot-`FAIL` auslösen!).
   - Inferenzlatenz bleibt bei `~27 ms`.
3. **Visuelles Grounding testen:**
   - **`shuf_wrist` vs. `shuf_state`** (`ablate_modalities.py`): `#0033` liegt bei `1,48×` vs. `1,17×`. Ein echter Video-Prior sollte **`shuf_wrist` erhöhen** (stärkere Bildnutzung, weniger Proprio-Shortcut).
   - **Visuelle Attribution:** Cross-Attention-Gewichte aus `DiTXBlock[0..5]` auf die `12×16` Wrist-Patches (oder Grad-CAM über [`dinov3_obs_encoder.py`](../third_party/ManiFlow_Policy/ManiFlow/maniflow/model/vision_2d/dinov3_obs_encoder.py#L317-L345) falls Adapter/Blöcke trainiert werden) → Fokus schärfer auf Folienkante, Falten und Fingerspitzen statt Kistenrand.

### Schritt 3: Hardware-Benchmark (Tier 1 & Tier 2 nach [`eval.md`](../data/rollouts/analysis/eval.md))
- **Tier 1 (12 Runs, ~15 Min) als Grounding-Filter:**
  Besonderes Augenmerk auf die drei harten visuellen Generalisierungs-Achsen:
  - **Achse 3 (Bauteile):** A-Säule → B-Säule → **Bauteil 3 (ungesehen)**,
  - **Achse 4 (Schichten):** L1 → L2 → **L3 (Bodenfolie / veränderter Hintergrund)**,
  - **Achse 5 (Reaktivität):** Mutwilliger Folienentzug bei $z_{50\%}$ (visuelle Erkennung statt Open-Loop).
- **Tier 2 (36 Runs, $N = 3$, ~50 Min) Kopf-an-Kopf gegen `#0033`:**
  **Im A–B–A–B-Wechsel** pro Bedingung ausführen, damit Folienabnutzung und Faltenbildung nicht systematisch das später getestete Modell benachteiligen.

---

## 7. Zusammenspiel mit HG-DAgger & RA-BC

Die drei Ansätze konkurrieren **nicht** technisch — sie wirken auf drei getrennten Ebenen und verstärken sich gegenseitig:

```text
1. HG-DAgger     = Daten-Ebene            (gezielte Rettungen an echten Policy-Fehlerzuständen)
2. RA-BC         = Action-Loss-Gewichtung (w_t aus prg_0008: Zögern/Fails runter, DAgger = 1.0)
3. FLARE (L_FL)  = Repräsentations-Ebene  (lernt visuelle Dynamik auf ALLEN Frames, inkl. Fails & Videos)
```

In Kombination ergibt sich ein extrem sauberes Gesamt-Objective (vgl. [`progress_head_and_rabc.md`](progress_head_and_rabc.md)):
$$\mathcal{L}_{\text{gesamt}} = \underbrace{w_t^{\text{RA-BC}} \cdot \big(\mathcal{L}_{\text{flow}} + \mathcal{L}_{\text{ct}}\big)}_{\text{nur saubere Aktionen + HG-DAgger}} \;+\; \underbrace{\lambda_{\text{FL}} \cdot \mathcal{L}_{\text{FL}}}_{\text{alle Frames inkl. Fails \& Video-only}}$$

### Empfohlene Reihenfolge (immer nur *eine* Achse gleichzeitig ändern!)
- **Falls Fokus = schnellstmögliche maximale Hardware-Erfolgsrate:**
  `#0033` in Tier 1/2 messen → **RA-BC** (~½ Tag, 0 Architekturrisiko) → **1 Runde HG-DAgger**.
- **Falls Fokus = Datenreduktion / Video-Prior / WAM-Forschungsbeitrag:**
  `#0033` bei `N = 75` (Baseline-Kurve) → **FLARE + Variante C** (`75 Teleop + 200 Video-only`) offline sauber beweisen → danach Hardware Tier 1/2 → optional **RA-BC + HG-DAgger** obendrauf schalten.

---

## 8. Ausblick Stufe 2 (erst wenn Stufe 1 positiv ist): Weg Richtung TTT / WAM-TTT

Erst wenn Stufe 1 nachweislich einen sauberen Future-Latent-Prior liefert (`fl_cos_sim >> fl_copy_cos_sim` und positiver Effekt in Variante B/C), sind zwei kleine TTT-Erweiterungen realistisch denkbar:

1. **Pfad 2A — Leichtes Test-Time Adaptation am `VisualAdapter` (PAD/MoVie-Prinzip):**
   - Bei neuem Bauteil (z. B. Heckleuchte) oder Lichtwechsel werden 1–3 kurze Bewegungen/Rollouts gefahren (ungelabelte Frames `(obs_t, obs_{t+Δ})`).
   - `DiTX` und `fl_projector` bleiben **eingefroren**; nur der kleine `VisualAdapter` (~0,6 M Params) macht `3–5` schnelle Gradientenschritte (`lr = 1e-4`, < 50 ms) auf $\mathcal{L}_{\text{FL}}$ (oder einem zusätzlichen FD-Head), mit Reset auf die Basisgewichte bei Szenenwechsel.
2. **Pfad 2B — Mini-WAM-TTT-Fast-Weight-Branch im `DiTX`:**
   - Ein kleiner Fast-Weight-MLP-Residual-Zweig ($f_W$ mit $\mathcal{L}_{\text{FL}} + \lambda \mathcal{L}_{\text{KVM}}$) an den visuellen Tokens.
   - **Realistische Voraussetzung:** Erst sinnvoll, sobald mehrere klar unterscheidbare Task-Varianten + gepaarte Video-Demos vorliegen, damit ein echtes Meta-Training die $(Q, K, V)$-Projektionen überhaupt ausrichten kann.

---

## 9. Experimentelle Ergebnisse Stufe 1 (`0046`–`0053`, 2026-12-01/02)

Die vollständige 2×5-Ablation (Variante B: FLARE `off=8`, `off=20`, DreamVLA Dynamic-Region Weighting und DreamVLA Block-Wise Future-$\Delta z$ Geometry Token) wurde symmetrisch auf **REL** (`#0033` → `0046`, `0048`–`0050`) und **ABS** (`#0045` → `0047`, `0051`–`0053`) durchgeführt und in [`flare_dreamvla_ablation_2x5_inv_ctrl_k20.md`](../data/rollouts/analysis/investigations/flare_ablation/flare_dreamvla_ablation_2x5_inv_ctrl_k20.md) dokumentiert.

- **REL-Sieger (`0050`, `off=20 + Dyn + Geom`):** `3D Pos MAE = 28,96 mm` (`-3,34 mm` vs. `#0033`), `Z MAE = 12,70 mm`, $Z_{\text{CL}} = +4,5 / -11,7\,\text{mm}$, `Latenz = 27,4 ms`, `val_fl_cos = 0.947` vs. Copy `0.916`, `val_fl_geom_mae = 26,0 mm` (`Gate = WARN`).
- **ABS-Sieger (`0052`, `off=20 + Dyn`):** `Z MAE = 14,84 mm` (`-2,8 mm` vs. `#0045`), `seed_std = 6,43 mm` (Bestwert aller 10 Runs), $Z_{\text{CL}} = -1,0 / -10,1\,\text{mm}$, $Z_{\text{OL,min}} = -1,0\,\text{mm}$, `CV_act = 0,274`, `Latenz = 28,6 ms` (`Gate = WARN`).
- **Entscheidung zu Variante C & Menschenvideos:** Da `DINOv3` eingefroren ist, der reine Aux-Loss-Gewinn bei ~10 % Offline-MAE liegt (bei leicht gesunkenem `shuf_wrist` auf REL) und die Tesollo DG5F einen starken Embodiment-Gap zu Menschenhänden hat, wird **Variante C (Video-only-Co-Training auf gefrorenem DINOv3) vorerst nicht implementiert**. Nächster Schritt ist der direkte Hardware-A/B-Test (`0050` vs. `#0033`, `0052` vs. `#0045`). Für ein zukünftiges Human-Video-Flywheel (z. B. Pappgefache / variable Boxhöhen) ist ein **embodiment-agnostischer Objekt-Flow-Ansatz (Im2Flow2Act-Prinzip: feste Übersichtskamera + SAM2/CoTracker3)** gegenüber Human-Hand-Retargeting oder reinem DINO-FLARE zu bevorzugen.

