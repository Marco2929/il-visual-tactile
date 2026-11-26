#!/usr/bin/env python3
"""Evaluate FZI plant tracking (corner-cutting, floor overshoot, hand-arm desync)
for state+k lookahead vs inverse-controller targets over all 306 real episodes.

Run inside ros2_dev:
    /ros2_ws/venv/bin/python /ros2_ws/data/rollouts/analysis/investigations/rtc_fzi_sim/test_corner_cutting_and_hand_desync.py
"""

import numpy as np
import zarr


def simulate_fzi_on_episode(st_ep, target_xyz, k_ctrl=1.5, dt=0.05):
    """Simulate first-order FZI plant v = k_ctrl * (tgt - actual) at 500 Hz."""
    n = len(target_xyz)
    pos = st_ep[0, :3].copy()
    traj = np.zeros((n, 3))
    sub = 25
    dts = dt / sub
    for t in range(n):
        tgt = target_xyz[t]
        for _ in range(sub):
            pos = pos + k_ctrl * (tgt - pos) * dts
        traj[t] = pos
    return traj


def main():
    base = "/ros2_ws/data/datasets/zarr_datasets"
    root_ns = zarr.open(f"{base}/foil_lifting_box.zarr", mode="r")
    state = root_ns["state"][:]
    ep_ends = root_ns["meta/episode_ends"][:]
    starts = np.concatenate([[0], ep_ends[:-1]])

    root_inv = zarr.open(f"{base}/foil_lifting_box_inv_ctrl.zarr", mode="r")
    act_inv = root_inv["action"][:]

    print("=== REAL-DATASET FZI PLANT TRACKING ON ALL 306 EPISODES (k_ctrl=1.5 1/s) ===")
    print(
        "  target type        | z_min error (mm) [>0 = STOPS TOO HIGH / misses foil, <0 = FLOOR OVERSHOOT] "
        "| peak speed ratio | hand_desync at z_min (deg)"
    )
    print(
        "                     |    p05     p50     p95   (frac >+10mm high)  (frac <-5mm deep)            "
        "|                  |"
    )

    for label, mode in [
        ("state + 1 (current)", ("shift", 1)),
        ("state + 2", ("shift", 2)),
        ("state + 4", ("shift", 4)),
        ("state + 6", ("shift", 6)),
        ("state + 8", ("shift", 8)),
        ("state + 10", ("shift", 10)),
        ("state + 12", ("shift", 12)),
        ("state + 14", ("shift", 14)),
        ("inv_ctrl (k=1.5)", ("inv", 0)),
    ]:
        zmin_errs = []
        spd_ratios = []
        hand_desyncs = []
        for s0, s1 in zip(starts, ep_ends):
            st = state[s0:s1]
            n = len(st)
            idx = np.arange(n)
            if mode[0] == "shift":
                k = mode[1]
                tgt_idx = np.minimum(idx + k, n - 1)
                tgt_xyz = st[tgt_idx, :3]
                cmd_hand = st[tgt_idx, 7:]
            else:
                tgt_xyz = act_inv[s0:s1, :3]
                cmd_hand = act_inv[s0:s1, 7:]

            exec_xyz = simulate_fzi_on_episode(st, tgt_xyz, k_ctrl=1.5)
            z_demo_min = st[:, 2].min()
            z_exec_min = exec_xyz[:, 2].min()
            zmin_errs.append((z_exec_min - z_demo_min) * 1000.0)

            v_demo = np.linalg.norm(np.diff(st[:, :3], axis=0), axis=-1) * 20.0
            v_exec = np.linalg.norm(np.diff(exec_xyz, axis=0), axis=-1) * 20.0
            m = v_demo > 0.05
            if np.any(m):
                spd_ratios.append(np.median(v_exec[m]) / np.median(v_demo[m]))

            t_exec_min = int(np.argmin(exec_xyz[:, 2]))
            t_demo_min = int(np.argmin(st[:, 2]))
            hand_desyncs.append(np.linalg.norm(cmd_hand[t_exec_min] - st[t_demo_min, 7:]))

        ze = np.array(zmin_errs)
        sr = np.array(spd_ratios)
        hd = np.array(hand_desyncs)
        print(
            f"  {label:18s} | {np.percentile(ze,5):+6.1f}  {np.median(ze):+6.1f}  {np.percentile(ze,95):+6.1f}  "
            f"({100*np.mean(ze>10):5.1f}% >+10mm)      ({100*np.mean(ze<-5):5.1f}% <-5mm)         "
            f"|      {np.median(sr):5.2f}x      |  {np.median(hd):5.1f} deg (p95={np.percentile(hd,95):5.1f})"
        )

    dwell_frames = []
    for s0, s1 in zip(starts, ep_ends):
        z = state[s0:s1, 2]
        dwell_frames.append(np.sum(z <= z.min() + 0.005))
    dwell_frames = np.array(dwell_frames)
    print(
        f"\nDemo dwell duration within 5mm of z_min: p10={np.percentile(dwell_frames,10):.0f}, "
        f"p25={np.percentile(dwell_frames,25):.0f}, p50={np.median(dwell_frames):.0f}, "
        f"p75={np.percentile(dwell_frames,75):.0f} frames ({np.median(dwell_frames)*50:.0f}ms median)"
    )

    print("\nAt t = t_zmin, comparing state[t_zmin + k] vs state[t_zmin]:")
    for k in [2, 4, 6, 8, 12]:
        hd = []
        zc = []
        for s0, s1 in zip(starts, ep_ends):
            ep = state[s0:s1]
            t_min = int(np.argmin(ep[:, 2]))
            t_k = min(len(ep) - 1, t_min + k)
            hd.append(np.linalg.norm(ep[t_k, 7:] - ep[t_min, 7:]))
            zc.append((ep[t_k, 2] - ep[t_min, 2]) * 1000.0)
        hd = np.array(hd)
        zc = np.array(zc)
        print(
            f"  k={k:2d} (+{k*50:3d}ms): dz p50={np.median(zc):+5.1f}mm p95={np.percentile(zc,95):+5.1f}mm | "
            f"hand_L2 p50={np.median(hd):4.1f}deg p95={np.percentile(hd,95):5.1f}deg"
        )


if __name__ == "__main__":
    main()
