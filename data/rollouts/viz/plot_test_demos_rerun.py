#!/usr/bin/env python3
"""Plot held-out test demos with Ground Truth and the 3 Ablation Checkpoints in Rerun.

Checkpoints compared:
  1. prg_0004_multitask: Multi-Task Baseline (Progress Regression + Grasp State Classification)
  2. prg_0005_cls_only: Classification Only (Grasp State Classification)
  3. prg_0006_reg_only: Regression Only (Continuous Progress Regression)

Streams logged per episode:
  - Synchronized Wrist (192x256) & Front (192x320) RGB cameras (JPEG encoded for high performance)
  - Continuous Progress curves [0, 1] with 80% and 90% threshold lines
  - Discrete Grasp State phases (0=APPROACH, 1=PINCH_CONTACT, 2=LIFT_SUCCESS, 3=MISS_OR_LOST)
  - End-effector Z height and Hand Grasp Signal
  - Interactive Tab-per-episode Blueprint with summary metrics markdown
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

# Add ManiFlow to sys.path robustly for both container and host execution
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
        "--split-json",
        type=str,
        default=str(ws_root / "data/datasets/zarr_datasets/progress_split_70_30.json"),
        help="Path to progress split manifest",
    )
    parser.add_argument(
        "--zarr-path",
        type=str,
        default=str(ws_root / "data/datasets/zarr_datasets/foil_lifting_box_progress.zarr"),
        help="Path to box progress zarr store",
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
        help="Plot all 167 held-out validation demo episodes",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="Comma-separated episode indices to plot (e.g. '37,78,81,210,274')",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=23,
        help="Default number of episodes to select (covering all retries + group samples)",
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
        default=3.2,
        help="Line stroke width for time series curves (default: 3.2 for bold graphs)",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.50,
        help="Exponential moving average alpha for probability smoothing (default: 0.50 for ~100ms window, robust against over-smoothing micro-slips)",
    )
    parser.add_argument(
        "--spawn",
        action="store_true",
        help="Spawn rerun viewer directly from script",
    )
    return parser.parse_args()


def load_checkpoints(models_dir: pathlib.Path, device: torch.device):
    """Load the 3 ablation checkpoints."""
    model_configs = {
        "prg_0004_multitask": "best_progress_head.pt",
        "prg_0005_cls_only": "best_progress_head.pt",
        "prg_0006_reg_only": "best_progress_head.pt",
    }
    models = {}
    meta = {}

    for name, fname in model_configs.items():
        ckpt_path = models_dir / name / fname
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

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
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[name] = m
        meta[name] = {
            "epoch": ckpt.get("epoch", "?"),
            "val_loss": ckpt.get("val_loss", float("nan")),
            "val_mae": ckpt.get("val_mae", float("nan")),
            "val_state_acc": ckpt.get("val_state_acc", float("nan")),
        }
        print(f"Loaded {name}: Ep {meta[name]['epoch']}, loss={meta[name]['val_loss']:.4f}, mae={meta[name]['val_mae']:.4f}")

    return models, meta


def select_episodes(val_demos, ep_ends, grasp_state_arr, args):
    """Select representative test demos ensuring 100% retry coverage and diverse groups."""
    if args.episodes:
        requested = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
        selected = [ep for ep in val_demos if int(ep["ep_idx"]) in requested]
        print(f"Selected {len(selected)} explicitly requested episodes: {[ep['ep_idx'] for ep in selected]}")
        return selected

    if args.all:
        print(f"Selected all {len(val_demos)} test demo episodes.")
        return val_demos

    # Categorize by group and retry status
    by_group = defaultdict(list)
    retries = []
    for ep in val_demos:
        idx = int(ep["ep_idx"])
        start = 0 if idx == 0 else int(ep_ends[idx - 1])
        end = int(ep_ends[idx])
        gs = grasp_state_arr[start:end]
        has_retry = bool(np.any(gs == 3))
        item = (ep, has_retry, end - start)
        by_group[ep["group"]].append(item)
        if has_retry:
            retries.append(item)

    print(f"Found {len(retries)} retry episodes across {len(by_group)} test demo groups.")

    # Always include all retries
    chosen = [item[0] for item in retries]
    chosen_idxs = {int(ep["ep_idx"]) for ep in chosen}

    # Add 1 clean sample from each group
    for g, items in by_group.items():
        cleans = [it for it in items if not it[1]]
        if cleans:
            clean_ep = cleans[0][0]
            if int(clean_ep["ep_idx"]) not in chosen_idxs:
                chosen.append(clean_ep)
                chosen_idxs.add(int(clean_ep["ep_idx"]))

    # Sort by episode index
    chosen.sort(key=lambda x: int(x["ep_idx"]))
    if len(chosen) > args.num_episodes:
        chosen = chosen[: args.num_episodes]

    print(f"Selected {len(chosen)} diverse test demo episodes (including {len(retries)} retries).")
    return chosen


def run_model_inference(tokens_arr, ep_start, ep_end, models, device, stride=4):
    """Run batch inference for the 3 progress head checkpoints."""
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


def create_episode_panel(ns: str, label: str):
    """Create blueprint panels for a single episode tab."""
    return rrb.Horizontal(
        rrb.Vertical(
            rrb.Spatial2DView(origin=f"/{ns}/wrist", name="Wrist Camera (RGB 192x256)"),
            rrb.Spatial2DView(origin=f"/{ns}/front", name="Front Camera (RGB 192x320)"),
            rrb.TextDocumentView(origin=f"/{ns}/meta", name="Episode Metrics & Info"),
            row_shares=[3, 3, 2],
        ),
        rrb.Vertical(
            rrb.TimeSeriesView(origin=f"/{ns}/progress", name="Continuous Progress [0..1]"),
            rrb.TimeSeriesView(origin=f"/{ns}/grasp_state", name="Discrete Grasp State [0..3]"),
            rrb.TimeSeriesView(origin=f"/{ns}/kinematics", name="Kinematics (EE Z, Grasp Signal)"),
            row_shares=[2, 2, 1],
        ),
        column_shares=[1, 1],
        name=label,
    )


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load split manifest
    with open(args.split_json) as f:
        split = json.load(f)
    val_demos = [ep for ep in split["val"] if ep["store"] == "demos"]
    print(f"Total validation demos in split: {len(val_demos)}")

    # Open Zarr dataset
    root = zarr.open(args.zarr_path, mode="r")
    tokens_arr = root["wrist_dinov3_tokens"]
    wrist_rgb_arr = root["wrist_rgb"]
    front_rgb_arr = root["front_rgb"]
    prog_arr = root["progress"]
    state_arr = root["grasp_state"]
    kin_arr = root["state"]
    ep_ends = root["meta"]["episode_ends"][:]

    # Load checkpoints
    models_dir = pathlib.Path(args.models_dir)
    models, model_meta = load_checkpoints(models_dir, device)

    # Select episodes
    selected_eps = select_episodes(val_demos, ep_ends, state_arr, args)

    # Initialize Rerun
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rr.init("test_demos_progress_ablation", spawn=args.spawn)

    tabs = []
    print(f"\nProcessing and logging {len(selected_eps)} test demo episodes to Rerun...")

    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]

    for ep in tqdm(selected_eps, desc="Logging episodes"):
        ep_idx = int(ep["ep_idx"])
        start = 0 if ep_idx == 0 else int(ep_ends[ep_idx - 1])
        end = int(ep_ends[ep_idx])
        L = end - start

        # Clean tab name
        short_name = ep["name"].split("/")[-1].replace("_success", "")
        group_short = ep["group"].replace("demo_", "").replace("foil_lifting_collection_", "").replace("folien_", "")
        
        # Ground truth
        gt_prog = np.asarray(prog_arr[start:end], dtype=np.float32)
        gt_state = np.asarray(state_arr[start:end], dtype=np.int64)
        has_retry = bool(np.any(gt_state == 3))
        
        tag = "RETRY" if has_retry else "CLEAN"
        ns = f"ep_{ep_idx:03d}_{tag.lower()}_{group_short}"
        label = f"[{tag}] Ep {ep_idx:03d} - {group_short}"
        tabs.append(create_episode_panel(ns, label))

        # Model inference
        preds = run_model_inference(tokens_arr, start, end, models, device, stride=args.stride)
        p_mt, s_mt, probs_mt = preds["prg_0004_multitask"]
        p_co, s_co, probs_co = preds["prg_0005_cls_only"]
        p_ro, s_ro, _ = preds["prg_0006_reg_only"]

        # Exponential Moving Average (EMA) filtering on Classification probabilities
        alpha = float(args.ema_alpha)
        s_co_ema = np.copy(s_co)
        if probs_co is not None:
            ema_p = np.zeros_like(probs_co)
            ema_p[0] = probs_co[0]
            for t in range(1, L):
                ema_p[t] = alpha * probs_co[t] + (1.0 - alpha) * ema_p[t - 1]
            s_co_ema = ema_p.argmax(axis=-1)

        # Per-episode metrics
        mae_mt = float(np.mean(np.abs(p_mt - gt_prog)))
        mae_ro = float(np.mean(np.abs(p_ro - gt_prog)))
        acc_mt = float(np.mean(s_mt == gt_state))
        acc_co = float(np.mean(s_co == gt_state))
        acc_ema = float(np.mean(s_co_ema == gt_state))

        # Jumps / transition counts (label flickering metric)
        jumps_gt = int(np.sum(gt_state[1:] != gt_state[:-1]))
        jumps_mt = int(np.sum(s_mt[1:] != s_mt[:-1]))
        jumps_co = int(np.sum(s_co[1:] != s_co[:-1]))
        jumps_ema = int(np.sum(s_co_ema[1:] != s_co_ema[:-1]))

        # Recall metrics
        pinch_mask = (gt_state == 1)
        pinch_rec_mt = float(np.mean(s_mt[pinch_mask] == 1)) if np.any(pinch_mask) else float("nan")
        pinch_rec_co = float(np.mean(s_co[pinch_mask] == 1)) if np.any(pinch_mask) else float("nan")
        pinch_rec_ema = float(np.mean(s_co_ema[pinch_mask] == 1)) if np.any(pinch_mask) else float("nan")

        miss_mask = (gt_state == 3)
        miss_rec_mt = float(np.mean(s_mt[miss_mask] == 3)) if np.any(miss_mask) else float("nan")
        miss_rec_co = float(np.mean(s_co[miss_mask] == 3)) if np.any(miss_mask) else float("nan")
        miss_rec_ema = float(np.mean(s_co_ema[miss_mask] == 3)) if np.any(miss_mask) else float("nan")

        def fmt_rec(v):
            return f"{v:.1%}" if not np.isnan(v) else "N/A (0 fr)"

        # Log Markdown metadata
        ep_mt = model_meta["prg_0004_multitask"]["epoch"]
        ep_co = model_meta["prg_0005_cls_only"]["epoch"]
        ep_ro = model_meta["prg_0006_reg_only"]["epoch"]
        meta_md = f"""# Episode {ep_idx:03d}: `{ep['name']}`
- **Group:** `{ep['group']}`
- **Length:** {L} frames ({L/20.0:.1f} s @ 20 Hz)
- **Status:** {'⚠️ **RETRY / RE-GRASP DETECTED** (grasp_state=3)' if has_retry else '✅ **Clean Single-Try Grasp**'}

---
### Model Performance (This Episode):
| Model | Configuration | Best Ep | Progress MAE | State Acc | Pinch (1) Recall | Miss (3) Recall | Jumps / Flickers |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ground Truth** | Reference Label | - | - | 100.0% | {fmt_rec(1.0 if np.any(pinch_mask) else float('nan'))} | {fmt_rec(1.0 if np.any(miss_mask) else float('nan'))} | **{jumps_gt}** transitions |
| **prg_0004_multitask** | Multi-Task Baseline | Ep {ep_mt:02d} | **{mae_mt:.4f}** | **{acc_mt:.1%}** | {fmt_rec(pinch_rec_mt)} | {fmt_rec(miss_rec_mt)} | {jumps_mt} transitions |
| **prg_0006_reg_only** | Regression Only | Ep {ep_ro:02d} | **{mae_ro:.4f}** | *(untrained)* | - | - | - |
| **prg_0005_cls_only (Raw)** | Classification Only | Ep {ep_co:02d} | *(untrained)* | **{acc_co:.1%}** | {fmt_rec(pinch_rec_co)} | {fmt_rec(miss_rec_co)} | {jumps_co} transitions |
| **prg_0005_cls_only (+EMA)** | **EMA Filter (α={alpha})** | Ep {ep_co:02d} | *(untrained)* | **{acc_ema:.1%}** | **{fmt_rec(pinch_rec_ema)}** | **{fmt_rec(miss_rec_ema)}** | **{jumps_ema}** transitions ({jumps_co - jumps_ema:+d}) |

---
### Grasp State Legend:
- `0`: **APPROACH** (Approaching the foil)
- `1`: **PINCH_CONTACT** (Closing / pinching foil)
- `2`: **LIFT_SUCCESS** (Lifting foil upwards)
- `3`: **MISS_OR_LOST** (Missed grasp, lost foil, or retry attempt)
"""
        rr.log(f"{ns}/meta", rr.TextDocument(meta_md, media_type=rr.MediaType.MARKDOWN), static=True)

        # Configure bold line series styles (SeriesLines) with custom widths and distinct colors
        lw = float(args.line_width)
        # Progress lines
        rr.log(f"{ns}/progress/ground_truth", rr.SeriesLines(widths=lw + 0.6, colors=[34, 197, 94], names="Ground Truth"), static=True)
        rr.log(f"{ns}/progress/multitask", rr.SeriesLines(widths=lw, colors=[37, 99, 235], names=f"Multi-Task (Ep {ep_mt:02d})"), static=True)
        rr.log(f"{ns}/progress/reg_only", rr.SeriesLines(widths=lw, colors=[249, 115, 22], names=f"Regression-Only (Ep {ep_ro:02d})"), static=True)
        rr.log(f"{ns}/progress/threshold_80", rr.SeriesLines(widths=max(1.2, lw - 1.2), colors=[239, 68, 68, 180], names="80% Threshold"), static=True)
        rr.log(f"{ns}/progress/gate_90", rr.SeriesLines(widths=max(1.2, lw - 1.2), colors=[168, 85, 247, 180], names="90% Gate"), static=True)

        # Grasp state lines
        rr.log(f"{ns}/grasp_state/ground_truth", rr.SeriesLines(widths=lw + 0.8, colors=[34, 197, 94], names="Ground Truth"), static=True)
        rr.log(f"{ns}/grasp_state/multitask", rr.SeriesLines(widths=lw, colors=[37, 99, 235], names=f"Multi-Task (Ep {ep_mt:02d})"), static=True)
        rr.log(f"{ns}/grasp_state/cls_only_raw", rr.SeriesLines(widths=lw, colors=[217, 70, 239], names=f"Cls-Only Raw (Ep {ep_co:02d})"), static=True)
        rr.log(f"{ns}/grasp_state/cls_only_ema", rr.SeriesLines(widths=lw + 0.4, colors=[245, 158, 11], names=f"Cls-Only + EMA (α={alpha})"), static=True)

        # Kinematics lines
        rr.log(f"{ns}/kinematics/ee_z", rr.SeriesLines(widths=lw - 0.2, colors=[14, 165, 233], names="EE Z (m)"), static=True)
        rr.log(f"{ns}/kinematics/grasp_signal", rr.SeriesLines(widths=lw - 0.2, colors=[244, 63, 94], names="Hand Closure (deg)"), static=True)

        # Preload visuals and kinematics
        wrist_imgs = wrist_rgb_arr[start:end]
        front_imgs = front_rgb_arr[start:end]
        kin = kin_arr[start:end]

        # Log timeline frames
        for f_i in range(L):
            t_sec = f_i / 20.0
            rr.set_time("demo_time", duration=t_sec)
            rr.set_time("frame", sequence=f_i)

            # JPEG encoded images (RGB -> BGR for opencv encode)
            w_jpg = cv2.imencode(".jpg", cv2.cvtColor(wrist_imgs[f_i], cv2.COLOR_RGB2BGR), jpeg_params)[1].tobytes()
            f_jpg = cv2.imencode(".jpg", cv2.cvtColor(front_imgs[f_i], cv2.COLOR_RGB2BGR), jpeg_params)[1].tobytes()
            rr.log(f"{ns}/wrist/image", rr.EncodedImage(contents=w_jpg, media_type="image/jpeg"))
            rr.log(f"{ns}/front/image", rr.EncodedImage(contents=f_jpg, media_type="image/jpeg"))

            # Continuous Progress curves
            rr.log(f"{ns}/progress/ground_truth", rr.Scalars(float(gt_prog[f_i])))
            rr.log(f"{ns}/progress/multitask", rr.Scalars(float(p_mt[f_i])))
            rr.log(f"{ns}/progress/reg_only", rr.Scalars(float(p_ro[f_i])))
            rr.log(f"{ns}/progress/threshold_80", rr.Scalars(0.80))
            rr.log(f"{ns}/progress/gate_90", rr.Scalars(0.90))

            # Discrete Grasp State curves
            rr.log(f"{ns}/grasp_state/ground_truth", rr.Scalars(float(gt_state[f_i])))
            rr.log(f"{ns}/grasp_state/multitask", rr.Scalars(float(s_mt[f_i])))
            rr.log(f"{ns}/grasp_state/cls_only_raw", rr.Scalars(float(s_co[f_i])))
            rr.log(f"{ns}/grasp_state/cls_only_ema", rr.Scalars(float(s_co_ema[f_i])))

            # Kinematics
            rr.log(f"{ns}/kinematics/ee_z", rr.Scalars(float(kin[f_i, 2])))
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
