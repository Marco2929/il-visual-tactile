#!/usr/bin/env python3
"""Plot held-out test demos and rollouts with Progress Head Checkpoints in Rerun.

Compares:
  - Multi-Task Champions:
      * prg_0004_multitask: Unweighted Multi-Task Baseline
      * prg_0007_mt_inv_freq: Inv-Freq Multi-Task (Top State Acc 91.50%, Lowest MAE 0.0596)
      * prg_0008_mt_sqrt_inv: Sqrt-Inv Multi-Task (Top End-of-Run Outcome Acc 99.48%)
  - Classification-Only Champions:
      * prg_0005_cls_only: Unweighted Classification Baseline
      * prg_0011_cls_sqrt_inv: Sqrt-Inv Cls (Top Human Micro-Slip Recall 43.05%, Retry Rec 88.85%)
      * prg_0012_cls_prioritized: Mission-Prioritized Cls (Top Lift Recall 94.72%)
  - Regression-Only:
      * prg_0006_reg_only: Unweighted Progress Regression Only

Layout Design (Prevents Plot Overcrowding):
  - Left Column: Wrist RGB (192x256), Front RGB (192x320), Episode Metrics & Info Markdown.
  - Right Column (Clean 4-Panel TimeSeries Split):
      1. Progress Curves [0..1]: Ground Truth, prg_0004, prg_0007, prg_0006, 80%/90% Gating lines.
      2. Grasp State [0..3] (Multi-Task): Ground Truth, prg_0004, prg_0007, prg_0008.
      3. Grasp State [0..3] (Classification-Only): Ground Truth, prg_0005, prg_0011, prg_0012 (+ EMA).
      4. Kinematics: End-Effector Z height (m), Hand Grasp Closure (deg).
"""

import argparse
from collections import defaultdict
import json
import os
import pathlib
import sys
import time

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
from tqdm import tqdm
import zarr

# Add ManiFlow to sys.path
for p in [
    pathlib.Path("/ros2_ws/third_party/ManiFlow_Policy/ManiFlow"),
    pathlib.Path("/home/mm/dev/il-visual-tactile/third_party/ManiFlow_Policy/ManiFlow"),
    pathlib.Path(__file__).resolve().parents[3] / "third_party" / "ManiFlow_Policy" / "ManiFlow",
    pathlib.Path(__file__).resolve().parents[1] / "third_party" / "ManiFlow_Policy" / "ManiFlow",
]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from maniflow.model.progress.progress_head_st import GRASP_STATE_NAMES, ProgressHeadST


def find_workspace_root():
    if pathlib.Path("/ros2_ws/data/datasets/zarr_datasets").exists():
        return pathlib.Path("/ros2_ws")
    return pathlib.Path(__file__).resolve().parents[1]


MODEL_PRESETS = {
    "baselines": [
        "prg_0004_multitask",
        "prg_0005_cls_only",
        "prg_0006_reg_only",
    ],
    "champions": [
        "prg_0004_multitask",
        "prg_0007_mt_inv_freq",
        "prg_0008_mt_sqrt_inv",
        "prg_0009_mt_prioritized",
        "prg_0005_cls_only",
        "prg_0010_cls_inv_freq",
        "prg_0011_cls_sqrt_inv",
        "prg_0012_cls_prioritized",
        "prg_0006_reg_only",
    ],
    "multitask": [
        "prg_0004_multitask",
        "prg_0007_mt_inv_freq",
        "prg_0008_mt_sqrt_inv",
        "prg_0009_mt_prioritized",
        "prg_0006_reg_only",
    ],
    "cls_only": [
        "prg_0005_cls_only",
        "prg_0010_cls_inv_freq",
        "prg_0011_cls_sqrt_inv",
        "prg_0012_cls_prioritized",
    ],
    "all": [
        "prg_0004_multitask",
        "prg_0005_cls_only",
        "prg_0006_reg_only",
        "prg_0007_mt_inv_freq",
        "prg_0008_mt_sqrt_inv",
        "prg_0009_mt_prioritized",
        "prg_0010_cls_inv_freq",
        "prg_0011_cls_sqrt_inv",
        "prg_0012_cls_prioritized",
    ],
}


def parse_args():
    ws_root = find_workspace_root()
    parser = argparse.ArgumentParser(description="Plot Test Demos with Progress Checkpoints in Rerun")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ws_root / "data/outputs/rerun/test_demos_progress_ablation.rrd"),
        help="Output .rrd file path",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="champions",
        choices=["baselines", "champions", "multitask", "cls_only", "all"],
        help="Model preset to load and display (default: champions)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Explicit list of model IDs to evaluate (overrides preset)",
    )
    parser.add_argument(
        "--split-json",
        type=str,
        default=str(ws_root / "data/datasets/zarr_datasets/progress_split_70_30.json"),
        help="Path to progress split manifest",
    )
    parser.add_argument(
        "--store",
        type=str,
        default="demos",
        choices=["demos", "rollouts", "both"],
        help="Store to select validation episodes from (default: demos)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(ws_root / "data/training/models/progress_heads"),
        help="Directory containing progress head model checkpoints",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Plot all held-out validation episodes in the selected store",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="Comma-separated episode indices to plot (e.g. '275,210,37,78,81')",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=23,
        help="Number of episodes to plot (default: 23 episodes, covering all retries + clean)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help="Temporal frame stride for inference (default: 4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device for inference",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG compression quality (1-100, default: 85 for small smooth rrd)",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=3.0,
        help="Line stroke width for time series curves",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.35,
        help="Exponential moving average alpha for probability smoothing (default: 0.35)",
    )
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Spawn rerun viewer directly from script",
    )
    return parser.parse_args()


def load_checkpoints(models_dir: pathlib.Path, model_names: list, device: torch.device):
    """Load model checkpoints dynamically."""
    models = {}
    meta = {}

    for name in model_names:
        ckpt_path = models_dir / name / "best_progress_head.pt"
        if not ckpt_path.exists():
            print(f"Warning: Checkpoint not found: {ckpt_path}. Skipping.")
            continue

        ckpt = torch.load(ckpt_path, map_location="cpu")
        feat_dim = ckpt.get("feature_dim", 384)
        num_classes = ckpt.get("num_classes", 4)
        temporal_layers = ckpt.get("temporal_layers", 2)
        use_tt = ckpt.get("use_temporal_transformer", True)

        m = ProgressHeadST(
            feature_dim=feat_dim,
            num_classes=num_classes,
            temporal_layers=temporal_layers,
            use_temporal_transformer=use_tt,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=False)
        m.eval()
        models[name] = m
        meta[name] = {
            "epoch": ckpt.get("epoch", "?"),
            "val_loss": ckpt.get("val_loss", float("nan")),
            "val_mae": ckpt.get("val_mae", float("nan")),
            "val_state_acc": ckpt.get("val_state_acc", float("nan")),
            "has_cls": (m.state_head is not None),
        }
        print(f"Loaded {name}: Ep {meta[name]['epoch']}, loss={meta[name]['val_loss']:.4f}, mae={meta[name]['val_mae']:.4f}")

    return models, meta


def select_episodes(val_items, stores, args):
    """Select representative test episodes ensuring coverage of slips, retries, and clean runs."""
    if args.episodes:
        requested = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
        selected = [ep for ep in val_items if int(ep["ep_idx"]) in requested]
        print(f"Selected {len(selected)} explicitly requested episodes: {[ep['ep_idx'] for ep in selected]}")
        return selected

    if args.all:
        print(f"Selected all {len(val_items)} episodes.")
        return val_items

    # Categorize by retry status (State 3 = MISS_OR_LOST / Real Retry or Slip)
    retries = []
    by_group = defaultdict(list)

    for ep in val_items:
        s_name = ep["store"]
        idx = int(ep["ep_idx"])
        store = stores[s_name]
        ends = store["ends"]
        start = 0 if idx == 0 else int(ends[idx - 1])
        end = int(ends[idx])
        gs = store["state"][start:end] if store["state"] is not None else np.zeros(end - start)
        has_retry = bool(np.any(gs == 3))
        item = (ep, has_retry, end - start)
        by_group[ep.get("group", s_name)].append(item)
        if has_retry:
            retries.append(item)

    print(f"Found {len(retries)} true retry episodes (with State 3) across {len(by_group)} groups.")

    # Always include ALL true retries (including Ep 275, 210, 81, 78, etc.)
    chosen = [item[0] for item in retries]
    chosen_idxs = {int(ep["ep_idx"]) for ep in chosen}

    # Add 1 clean sample from each group for balanced representation
    for g, items in by_group.items():
        clean_samples = [it for it in items if not it[1]]
        if clean_samples:
            clean_ep = clean_samples[0][0]
            if int(clean_ep["ep_idx"]) not in chosen_idxs:
                chosen.append(clean_ep)
                chosen_idxs.add(int(clean_ep["ep_idx"]))
        if args.num_episodes and len(chosen) >= args.num_episodes:
            break

    chosen.sort(key=lambda x: int(x["ep_idx"]))
    print(f"Selected {len(chosen)} diverse episodes for Rerun visualization: {[ep['ep_idx'] for ep in chosen]}")
    return chosen


def run_model_inference(tokens_arr, ep_start, ep_end, models, device, stride=4):
    """Run batch inference for loaded progress head checkpoints."""
    L = ep_end - ep_start
    idx_matrix = []
    for t in range(ep_start, ep_end):
        t0 = t
        t1 = max(ep_start, t - stride)
        t2 = max(ep_start, t - 2 * stride)
        t3 = max(ep_start, t - 3 * stride)
        idx_matrix.append([t0, t1, t2, t3])

    all_indices = np.array(idx_matrix)
    unique_indices, inverse = np.unique(all_indices, return_inverse=True)
    tok_read = tokens_arr[unique_indices].astype(np.float32)
    inp = torch.from_numpy(tok_read[inverse].reshape(L, 4, 192, 384)).to(device)

    preds = {}
    with torch.no_grad():
        for name, m in models.items():
            out = m(inp, return_state=True)
            if isinstance(out, tuple):
                prog, state_logits = out
                prog_np = prog.squeeze(-1).cpu().numpy()
                state_np = state_logits.argmax(-1).cpu().numpy()
                probs_np = torch.softmax(state_logits, dim=-1).cpu().numpy()
            else:
                prog_np = out.squeeze(-1).cpu().numpy()
                state_np = np.zeros(L, dtype=np.int64)
                probs_np = None
            preds[name] = (prog_np, state_np, probs_np)

    return preds


def create_episode_panel(ns: str, label: str, alpha: float = 0.35):
    """Create blueprint panels for a single episode tab.
    
    CRITICAL DESIGN: Split time series into 4 distinct views so that no single
    plot field has more than 3-4 curves, avoiding visual clutter!
    """
    return rrb.Horizontal(
        # Left side: Cameras and episode text metadata
        rrb.Vertical(
            rrb.Spatial2DView(origin=f"/{ns}/wrist", name="Wrist Camera (RGB 192x256)"),
            rrb.Spatial2DView(origin=f"/{ns}/front", name="Front Camera (RGB 192x320)"),
            rrb.TextDocumentView(origin=f"/{ns}/meta", name="Episode Metrics & Model Summary"),
            row_shares=[3, 3, 2],
        ),
        # Right side: Separate un-cluttered plot views
        rrb.Vertical(
            rrb.TimeSeriesView(origin=f"/{ns}/progress", name="1. Continuous Progress [0..1] (Multi-Task & Reg)"),
            rrb.TimeSeriesView(origin=f"/{ns}/state_multitask", name=f"2. Grasp State [0..3] (Multi-Task, EMA α={alpha:.2f})"),
            rrb.TimeSeriesView(origin=f"/{ns}/state_clsonly", name=f"3. Grasp State [0..3] (Cls-Only, EMA α={alpha:.2f})"),
            rrb.TimeSeriesView(origin=f"/{ns}/kinematics", name="4. Kinematics (EE Z, Hand Grasp Signal)"),
            row_shares=[2, 2, 2, 1],
        ),
        column_shares=[1, 1],
        name=label,
    )


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Determine models to load
    model_names = args.models or MODEL_PRESETS.get(args.preset, MODEL_PRESETS["champions"])
    print(f"Models to visualize ({args.preset}): {model_names}")

    # Load split manifest
    with open(args.split_json) as f:
        split = json.load(f)

    ws_root = find_workspace_root()
    split_dir = pathlib.Path(args.split_json).parent

    # Open stores
    stores_cfg = split["metadata"]["stores"]
    stores = {}
    for s_name, s_path in stores_cfg.items():
        if not os.path.exists(s_path):
            alt_path = str(split_dir / os.path.basename(s_path.rstrip("/")))
            if os.path.exists(alt_path):
                s_path = alt_path
        root = zarr.open(s_path, mode="r")
        grp = root["data"] if "data" in root else root
        stores[s_name] = {
            "root": root,
            "tokens": grp["wrist_dinov3_tokens"],
            "wrist_rgb": grp["wrist_rgb"] if "wrist_rgb" in grp else None,
            "front_rgb": grp["front_rgb"] if "front_rgb" in grp else None,
            "progress": grp["progress"],
            "state": grp["grasp_state"][:] if "grasp_state" in grp else None,
            "kin": grp["state"][:] if "state" in grp else None,
            "ends": root["meta/episode_ends"][:] if "meta/episode_ends" in root else (grp["meta/episode_ends"][:] if "meta/episode_ends" in grp else None),
        }

    # Filter val items
    val_items = split["val"]
    if args.store == "demos":
        val_items = [ep for ep in val_items if ep["store"] == "demos"]
    elif args.store == "rollouts":
        val_items = [ep for ep in val_items if ep["store"] == "rollouts"]
    print(f"Filtered validation episodes ({args.store}): {len(val_items)}")

    # Load checkpoints
    models_dir = pathlib.Path(args.models_dir)
    models, model_meta = load_checkpoints(models_dir, model_names, device)
    if not models:
        print("No models loaded. Exiting.")
        return

    # Select episodes
    selected_eps = select_episodes(val_items, stores, args)

    # Initialize Rerun
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("progress_head_ablation_rerun", spawn=args.spawn)

    tabs = []
    print(f"\nProcessing and logging {len(selected_eps)} episodes to Rerun...")

    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
    alpha = args.ema_alpha
    lw = float(args.line_width)

    for ep in tqdm(selected_eps, desc="Logging episodes"):
        s_name = ep["store"]
        ep_idx = int(ep["ep_idx"])
        store = stores[s_name]
        ends = store["ends"]
        start = 0 if ep_idx == 0 else int(ends[ep_idx - 1])
        end = int(ends[ep_idx])
        L = end - start

        # Ground truth
        gt_prog = np.asarray(store["progress"][start:end], dtype=np.float32)
        gt_state = np.asarray(store["state"][start:end], dtype=np.int64) if store["state"] is not None else np.zeros(L, dtype=np.int64)
        has_retry = bool(np.any(gt_state == 3))
        has_slip = bool(np.any(gt_state == 1))

        tag = "RETRY" if has_retry else ("SLIP" if has_slip else "CLEAN")
        group_short = ep.get("group", s_name).replace("demo_", "").replace("foil_lifting_collection_", "").replace("folien_", "")
        ns = f"ep_{ep_idx:03d}_{s_name}_{tag.lower()}"
        label = f"[{tag}] Ep {ep_idx:03d} ({s_name})"
        tabs.append(create_episode_panel(ns, label, alpha=alpha))

        # Model inference
        preds = run_model_inference(store["tokens"], start, end, models, device, stride=args.stride)

        # Apply Exponential Moving Average (EMA) smoothing on probabilities
        if alpha is not None and alpha > 0 and alpha < 1.0:
            smoothed_preds = {}
            for m_name, (p_val, s_val, probs) in preds.items():
                if probs is not None:
                    ema_p = np.zeros_like(probs)
                    ema_p[0] = probs[0]
                    for t in range(1, L):
                        ema_p[t] = alpha * probs[t] + (1.0 - alpha) * ema_p[t - 1]
                    s_smooth = ema_p.argmax(axis=-1)
                else:
                    s_smooth = s_val
                smoothed_preds[m_name] = (p_val, s_smooth, probs)
            preds = smoothed_preds

        # Build Markdown comparison table for this episode
        ep_rows = []
        for m_name in model_names:
            if m_name not in preds:
                continue
            p_val, s_val, probs = preds[m_name]
            has_cls = model_meta[m_name]["has_cls"]
            ep_num = model_meta[m_name]["epoch"]

            mae_str = f"{float(np.mean(np.abs(p_val - gt_prog))):.4f}" if "reg" in m_name or "mt" in m_name or "multitask" in m_name else "-"
            acc_str = f"{float(np.mean(s_val == gt_state)):.1%}" if has_cls else "-"

            # Slip & Retry recall on this episode
            slip_mask = (gt_state == 1)
            slip_rec_str = f"{float(np.mean(s_val[slip_mask] == 1)):.1%}" if has_cls and np.any(slip_mask) else "-"
            retry_mask = (gt_state == 3)
            retry_rec_str = f"{float(np.mean(s_val[retry_mask] == 3)):.1%}" if has_cls and np.any(retry_mask) else "-"

            # Final frame prediction
            final_pred_str = GRASP_STATE_NAMES[s_val[-1]] if has_cls else f"p={p_val[-1]:.2f}"
            ep_rows.append(f"| **{m_name}** | Ep {ep_num} | {mae_str} | {acc_str} | {slip_rec_str} | {retry_rec_str} | `{final_pred_str}` |")

        gt_end_label = GRASP_STATE_NAMES[gt_state[-1]]
        meta_md = f"""# Episode {ep_idx:03d} (`{s_name}`): {tag}
- **Store / Group:** `{s_name}` / `{group_short}`
- **Length:** {L} frames ({L/20.0:.1f} s @ 20 Hz)
- **Ground Truth End State:** `{gt_end_label}` ({'✅ SUCCESS' if gt_state[-1] == 2 else '❌ FAILURE/RETRY'})

---
### Model Performance (This Episode):
| Model | Epoch | Prog MAE | State Acc | Pinch (1) Rec | Miss (3) Rec | End Frame Pred |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth** | Reference | - | 100.0% | 100.0% | 100.0% | `{gt_end_label}` |
""" + "\n".join(ep_rows) + """

---
### Grasp State Legend:
- `0`: **APPROACH**
- `1`: **PINCH_CONTACT** (Foil contact / micro-slip)
- `2`: **LIFT_SUCCESS** (Stable lift)
- `3`: **MISS_OR_LOST** (Missed pinch, dropped foil, retry)
"""
        rr.log(f"{ns}/meta", rr.TextDocument(meta_md, media_type=rr.MediaType.MARKDOWN), static=True)

        # Configure time series styling per separate view to prevent clutter
        # 1. Progress View: GT + MT baseline + MT champions + Reg baseline + Gates
        rr.log(f"{ns}/progress/ground_truth", rr.SeriesLines(widths=lw + 0.6, colors=[34, 197, 94], names="Ground Truth"), static=True)
        if "prg_0004_multitask" in preds:
            rr.log(f"{ns}/progress/prg_0004_baseline", rr.SeriesLines(widths=lw, colors=[37, 99, 235], names="Baseline MT (prg_0004)"), static=True)
        if "prg_0007_mt_inv_freq" in preds:
            rr.log(f"{ns}/progress/prg_0007_inv_freq", rr.SeriesLines(widths=lw, colors=[6, 182, 212], names="MT Inv-Freq (prg_0007)"), static=True)
        if "prg_0008_mt_sqrt_inv" in preds:
            rr.log(f"{ns}/progress/prg_0008_sqrt_inv", rr.SeriesLines(widths=lw + 0.2, colors=[168, 85, 247], names="Champion MT Sqrt-Inv (prg_0008)"), static=True)
        if "prg_0006_reg_only" in preds:
            rr.log(f"{ns}/progress/prg_0006_reg_only", rr.SeriesLines(widths=lw, colors=[249, 115, 22], names="Reg-Only (prg_0006)"), static=True)
        rr.log(f"{ns}/progress/gate_80", rr.SeriesLines(widths=max(1.0, lw - 1.2), colors=[239, 68, 68, 160], names="80% Gate"), static=True)
        rr.log(f"{ns}/progress/gate_90", rr.SeriesLines(widths=max(1.0, lw - 1.2), colors=[168, 85, 247, 160], names="90% Gate"), static=True)

        # 2. Grasp State: Multi-Task Models
        rr.log(f"{ns}/state_multitask/ground_truth", rr.SeriesLines(widths=lw + 0.8, colors=[34, 197, 94], names="Ground Truth"), static=True)
        if "prg_0004_multitask" in preds:
            rr.log(f"{ns}/state_multitask/prg_0004_baseline", rr.SeriesLines(widths=lw, colors=[37, 99, 235], names="MT Baseline (0004)"), static=True)
        if "prg_0007_mt_inv_freq" in preds:
            rr.log(f"{ns}/state_multitask/prg_0007_inv_freq", rr.SeriesLines(widths=lw, colors=[6, 182, 212], names="MT Inv-Freq (0007)"), static=True)
        if "prg_0008_mt_sqrt_inv" in preds:
            rr.log(f"{ns}/state_multitask/prg_0008_sqrt_inv", rr.SeriesLines(widths=lw + 0.2, colors=[168, 85, 247], names="MT Sqrt-Inv (0008)"), static=True)
        if "prg_0009_mt_prioritized" in preds:
            rr.log(f"{ns}/state_multitask/prg_0009_prioritized", rr.SeriesLines(widths=lw, colors=[249, 115, 22], names="MT Prioritized (0009)"), static=True)

        # 3. Grasp State: Classification-Only Models
        rr.log(f"{ns}/state_clsonly/ground_truth", rr.SeriesLines(widths=lw + 0.8, colors=[34, 197, 94], names="Ground Truth"), static=True)
        if "prg_0005_cls_only" in preds:
            rr.log(f"{ns}/state_clsonly/prg_0005_baseline", rr.SeriesLines(widths=lw, colors=[217, 70, 239], names="Cls Baseline (0005)"), static=True)
        if "prg_0010_cls_inv_freq" in preds:
            rr.log(f"{ns}/state_clsonly/prg_0010_inv_freq", rr.SeriesLines(widths=lw, colors=[6, 182, 212], names="Cls Inv-Freq (0010)"), static=True)
        if "prg_0011_cls_sqrt_inv" in preds:
            rr.log(f"{ns}/state_clsonly/prg_0011_sqrt_inv", rr.SeriesLines(widths=lw + 0.2, colors=[245, 158, 11], names="Cls Sqrt-Inv (0011)"), static=True)
        if "prg_0012_cls_prioritized" in preds:
            rr.log(f"{ns}/state_clsonly/prg_0012_prioritized", rr.SeriesLines(widths=lw, colors=[239, 68, 68], names="Cls Prioritized (0012)"), static=True)

        # 4. Kinematics
        rr.log(f"{ns}/kinematics/ee_z", rr.SeriesLines(widths=lw - 0.2, colors=[14, 165, 233], names="EE Z (m)"), static=True)
        rr.log(f"{ns}/kinematics/grasp_signal", rr.SeriesLines(widths=lw - 0.2, colors=[244, 63, 94], names="Hand Closure (deg)"), static=True)

        # Preload visuals and kinematics
        wrist_imgs = store["wrist_rgb"][start:end]
        front_imgs = store["front_rgb"][start:end]
        kin = store["kin"][start:end] if store["kin"] is not None else None

        # Log timeline frames
        for f_i in range(L):
            t_sec = f_i / 20.0
            rr.set_time("demo_time", duration=t_sec)
            rr.set_time("frame", sequence=f_i)

            # JPEG encoded images
            w_jpg = cv2.imencode(".jpg", cv2.cvtColor(wrist_imgs[f_i], cv2.COLOR_RGB2BGR), jpeg_params)[1].tobytes()
            f_jpg = cv2.imencode(".jpg", cv2.cvtColor(front_imgs[f_i], cv2.COLOR_RGB2BGR), jpeg_params)[1].tobytes()
            rr.log(f"{ns}/wrist/image", rr.EncodedImage(contents=w_jpg, media_type="image/jpeg"))
            rr.log(f"{ns}/front/image", rr.EncodedImage(contents=f_jpg, media_type="image/jpeg"))

            # 1. Continuous Progress View
            rr.log(f"{ns}/progress/ground_truth", rr.Scalars(float(gt_prog[f_i])))
            if "prg_0004_multitask" in preds:
                rr.log(f"{ns}/progress/prg_0004_baseline", rr.Scalars(float(preds["prg_0004_multitask"][0][f_i])))
            if "prg_0007_mt_inv_freq" in preds:
                rr.log(f"{ns}/progress/prg_0007_inv_freq", rr.Scalars(float(preds["prg_0007_mt_inv_freq"][0][f_i])))
            if "prg_0008_mt_sqrt_inv" in preds:
                rr.log(f"{ns}/progress/prg_0008_sqrt_inv", rr.Scalars(float(preds["prg_0008_mt_sqrt_inv"][0][f_i])))
            if "prg_0006_reg_only" in preds:
                rr.log(f"{ns}/progress/prg_0006_reg_only", rr.Scalars(float(preds["prg_0006_reg_only"][0][f_i])))
            rr.log(f"{ns}/progress/gate_80", rr.Scalars(0.80))
            rr.log(f"{ns}/progress/gate_90", rr.Scalars(0.90))

            # 2. Grasp State: Multi-Task Models
            rr.log(f"{ns}/state_multitask/ground_truth", rr.Scalars(float(gt_state[f_i])))
            if "prg_0004_multitask" in preds:
                rr.log(f"{ns}/state_multitask/prg_0004_baseline", rr.Scalars(float(preds["prg_0004_multitask"][1][f_i])))
            if "prg_0007_mt_inv_freq" in preds:
                rr.log(f"{ns}/state_multitask/prg_0007_inv_freq", rr.Scalars(float(preds["prg_0007_mt_inv_freq"][1][f_i])))
            if "prg_0008_mt_sqrt_inv" in preds:
                rr.log(f"{ns}/state_multitask/prg_0008_sqrt_inv", rr.Scalars(float(preds["prg_0008_mt_sqrt_inv"][1][f_i])))
            if "prg_0009_mt_prioritized" in preds:
                rr.log(f"{ns}/state_multitask/prg_0009_prioritized", rr.Scalars(float(preds["prg_0009_mt_prioritized"][1][f_i])))

            # 3. Grasp State: Classification-Only Models
            rr.log(f"{ns}/state_clsonly/ground_truth", rr.Scalars(float(gt_state[f_i])))
            if "prg_0005_cls_only" in preds:
                rr.log(f"{ns}/state_clsonly/prg_0005_baseline", rr.Scalars(float(preds["prg_0005_cls_only"][1][f_i])))
            if "prg_0010_cls_inv_freq" in preds:
                rr.log(f"{ns}/state_clsonly/prg_0010_inv_freq", rr.Scalars(float(preds["prg_0010_cls_inv_freq"][1][f_i])))
            if "prg_0011_cls_sqrt_inv" in preds:
                rr.log(f"{ns}/state_clsonly/prg_0011_sqrt_inv", rr.Scalars(float(preds["prg_0011_cls_sqrt_inv"][1][f_i])))
            if "prg_0012_cls_prioritized" in preds:
                rr.log(f"{ns}/state_clsonly/prg_0012_prioritized", rr.Scalars(float(preds["prg_0012_cls_prioritized"][1][f_i])))

            # 4. Kinematics
            if kin is not None:
                rr.log(f"{ns}/kinematics/ee_z", rr.Scalars(float(kin[f_i, 2])))
                if kin.shape[1] >= 15:
                    rr.log(f"{ns}/kinematics/grasp_signal", rr.Scalars(float(kin[f_i, 7:15].sum())))

    # Send Blueprint
    blueprint = rrb.Blueprint(
        rrb.Tabs(*tabs),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)

    # Save to file
    rr.save(str(out_path))
    file_mb = os.path.getsize(str(out_path)) / (1024 * 1024)
    print(f"\n[Done] Rerun recording successfully saved to: {out_path} ({file_mb:.1f} MB)")


if __name__ == "__main__":
    main()
