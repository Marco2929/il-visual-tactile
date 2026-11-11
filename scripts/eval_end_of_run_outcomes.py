#!/usr/bin/env python3
"""Comprehensive End-of-Run Outcome Evaluation across Progress Head Checkpoints.

Evaluates how accurately models predict task outcome (Success vs Failure)
at the end of an episode across:
  - 167 Held-out Human Test Demos
  - 27 Held-out Autonomous Rollouts (including real drops, misses, timeouts)
  - Full Validation Split (194 episodes)
"""

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import zarr
from tqdm import tqdm

for p in [
    pathlib.Path("/ros2_ws/third_party/ManiFlow_Policy/ManiFlow"),
    pathlib.Path("/home/mm/dev/il-visual-tactile/third_party/ManiFlow_Policy/ManiFlow"),
]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from maniflow.model.progress.progress_head_st import GRASP_STATE_NAMES, ProgressHeadST


def load_models(models_dir: pathlib.Path, device: torch.device, names: List[str]):
    models = {}
    meta = {}
    for name in names:
        ckpt_path = models_dir / name / "best_progress_head.pt"
        if not ckpt_path.exists():
            print(f"Skipping {name}: {ckpt_path} not found.")
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu")
        m = ProgressHeadST(
            feature_dim=ckpt.get("feature_dim", 384),
            num_classes=ckpt.get("num_classes", 4),
            temporal_layers=ckpt.get("temporal_layers", 2),
            use_temporal_transformer=ckpt.get("use_temporal_transformer", True),
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=False)
        m.eval()
        models[name] = m
        meta[name] = ckpt.get("epoch", "?")
    return models, meta


def run_eval(model_names: List[str] = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None, help="Model IDs to evaluate")
    parser.add_argument("--split_json", default="data/datasets/zarr_datasets/progress_split_70_30.json")
    parser.add_argument("--models_dir", default="data/training/models/progress_heads")
    parser.add_argument("--stride", type=int, default=4)
    args, _ = parser.parse_known_args()

    names = args.models or model_names or [
        "prg_0004_multitask",
        "prg_0005_cls_only",
        "prg_0006_reg_only",
        "prg_0007_mt_inv_freq",
        "prg_0009_mt_prioritized",
    ]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    models_dir = pathlib.Path(args.models_dir)
    models, meta = load_models(models_dir, device, names)
    print(f"Models loaded: {list(models.keys())} (epochs: {meta})")
    if not models:
        print("No models loaded. Exiting.")
        return

    split_path = pathlib.Path(args.split_json)
    if not split_path.exists():
        split_path = pathlib.Path("data/zarr_datasets/progress_split_70_30.json")
    manifest = json.loads(split_path.read_text())
    val_items = manifest["val"]

    # Open stores
    stores = {}
    for s_name, s_path in manifest["metadata"]["stores"].items():
        if not os.path.exists(s_path):
            alt_path = str(split_path.parent / os.path.basename(s_path.rstrip("/")))
            if os.path.exists(alt_path):
                s_path = alt_path
        root = zarr.open(s_path, mode="r")
        grp = root["data"] if "data" in root else root
        stores[s_name] = {
            "tokens": grp["wrist_dinov3_tokens"],
            "progress": grp["progress"][:],
            "state": grp["grasp_state"][:] if "grasp_state" in grp else None,
            "ends": root["meta/episode_ends"][:] if "meta/episode_ends" in root else grp["meta/episode_ends"][:],
        }

    print(f"Total validation episodes: {len(val_items)}")

    # Metrics accumulators per model
    # Full frame predictions
    all_gt_states = []
    all_model_preds = {m: [] for m in models}
    
    # End of run outcome predictions
    demo_correct = {m: 0 for m in models}
    demo_total = 0
    rollout_correct = {m: 0 for m in models}
    rollout_total = 0

    for item in tqdm(val_items, desc="Evaluating episodes"):
        s_name = item["store"]
        ep_idx = int(item["ep_idx"])
        is_demo = (s_name == "demos")
        if is_demo:
            demo_total += 1
        else:
            rollout_total += 1

        s_info = stores[s_name]
        ends = s_info["ends"]
        start = 0 if ep_idx == 0 else int(ends[ep_idx - 1])
        end = int(ends[ep_idx])
        L = end - start

        gt_state = s_info["state"][start:end] if s_info["state"] is not None else np.zeros(L, dtype=np.int64)
        gt_prog = s_info["progress"][start:end]
        all_gt_states.extend(gt_state)

        stride = args.stride
        idx_matrix = [
            [t, max(start, t - stride), max(start, t - 2 * stride), max(start, t - 3 * stride)]
            for t in range(start, end)
        ]
        all_indices = np.array(idx_matrix)
        unique_indices, inverse = np.unique(all_indices, return_inverse=True)
        tok_read = s_info["tokens"][unique_indices].astype(np.float32)
        inp = torch.from_numpy(tok_read[inverse].reshape(L, 4, 192, 384)).to(device)

        gt_end_state = int(gt_state[-1])
        # Outcome: 1 for success (LIFT_SUCCESS=2), 0 for failure (MISS_RETRY=3, PINCH_SLIP=1, APPROACH=0)
        gt_is_success = (gt_end_state == 2)

        with torch.no_grad():
            for m_name, model in models.items():
                if model.state_head is not None:
                    out = model(inp, return_state=True)
                    s_pred = out[1].argmax(-1).cpu().numpy()
                    all_model_preds[m_name].extend(s_pred)
                    pred_is_success = (int(s_pred[-1]) == 2)
                else:
                    out = model(inp)
                    p_pred = out[0].squeeze(-1).cpu().numpy() if isinstance(out, tuple) else out.squeeze(-1).cpu().numpy()
                    # For regression-only: progress >= 0.90 indicates task success
                    pred_is_success = (float(p_pred[-1]) >= 0.90)
                    all_model_preds[m_name].extend(np.zeros(L, dtype=np.int64))

                if pred_is_success == gt_is_success:
                    if is_demo:
                        demo_correct[m_name] += 1
                    else:
                        rollout_correct[m_name] += 1

    all_gt_states = np.array(all_gt_states)
    total_eps = demo_total + rollout_total

    print("\n" + "=" * 120)
    print(f" COMPREHENSIVE OUTCOME & METRICS COMPARISON (Validation: {total_eps} eps, {len(all_gt_states)} frames)")
    print("=" * 120)
    header = f"{'Model':<25} | {'Best Ep':<7} | {'State Acc':<9} | {'Lift Rec':<9} | {'Slip Rec':<9} | {'Retry Rec':<9} | {'Demo Outc':<11} | {'Rollout Outc':<12} | {'Combined':<9}"
    print(header)
    print("-" * 120)

    results_summary = {}

    for m_name in models:
        m_preds = np.array(all_model_preds[m_name])
        has_cls = (models[m_name].state_head is not None)

        if has_cls:
            acc = np.mean(m_preds == all_gt_states) * 100.0
            mask_lift = (all_gt_states == 2)
            lift_rec = (np.mean(m_preds[mask_lift] == 2) * 100.0) if np.any(mask_lift) else 0.0
            mask_slip = (all_gt_states == 1)
            slip_rec = (np.mean(m_preds[mask_slip] == 1) * 100.0) if np.any(mask_slip) else 0.0
            mask_retry = (all_gt_states == 3)
            retry_rec = (np.mean(m_preds[mask_retry] == 3) * 100.0) if np.any(mask_retry) else 0.0
        else:
            acc = 0.0
            lift_rec = 0.0
            slip_rec = 0.0
            retry_rec = 0.0

        demo_acc = (demo_correct[m_name] / max(1, demo_total)) * 100.0
        rollout_acc = (rollout_correct[m_name] / max(1, rollout_total)) * 100.0
        comb_acc = ((demo_correct[m_name] + rollout_correct[m_name]) / max(1, total_eps)) * 100.0

        acc_str = f"{acc:.2f}%" if has_cls else "N/A (reg)"
        lift_str = f"{lift_rec:.2f}%" if has_cls else "N/A"
        slip_str = f"{slip_rec:.2f}%" if has_cls else "N/A"
        retry_str = f"{retry_rec:.2f}%" if has_cls else "N/A"

        row = (
            f"{m_name:<25} | Ep {meta.get(m_name, '?'):<4} | {acc_str:<9} | {lift_str:<9} | {slip_str:<9} | "
            f"{retry_str:<9} | {demo_correct[m_name]}/{demo_total} ({demo_acc:.1f}%) | "
            f"{rollout_correct[m_name]}/{rollout_total} ({rollout_acc:.1f}%) | {comb_acc:.2f}%"
        )
        print(row)

        results_summary[m_name] = {
            "epoch": meta.get(m_name, "?"),
            "state_acc": float(acc) if has_cls else None,
            "lift_recall": float(lift_rec) if has_cls else None,
            "slip_recall": float(slip_rec) if has_cls else None,
            "retry_recall": float(retry_rec) if has_cls else None,
            "demo_outcome_acc": float(demo_acc),
            "rollout_outcome_acc": float(rollout_acc),
            "combined_outcome_acc": float(comb_acc),
        }

    print("=" * 120 + "\n")

    summary_file = pathlib.Path("data/rollouts/analysis/investigations/progress_head_ablation/ablation_metrics_summary.json")
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Summary saved to {summary_file}")


if __name__ == "__main__":
    run_eval()
