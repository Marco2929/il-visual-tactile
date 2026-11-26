#!/usr/bin/env python3
"""Analyze real hardware rollout logs for DRTC cadence, RTC slice mismatch,
buffer starvation, /target_frame regularity, FZI tracking lag, and
chunk-boundary backward pullback.

Run inside ros2_dev:
    /ros2_ws/venv/bin/python /ros2_ws/data/rollouts/analysis/investigations/rtc_fzi_sim/analyze_rollouts.py
"""

import json
import os
import sys
import numpy as np

sys.path.insert(0, "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow")
from cond_preprocess import setup_kinematics, compute_fk

ARM_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def analyze_rollout(chain, label, rdir):
    print(f"\n{'='*80}")
    print(f"ROLLOUT: {label} ({rdir})")
    print(f"{'='*80}")

    chunks = load_jsonl(os.path.join(rdir, "chunks.jsonl"))
    buf = load_jsonl(os.path.join(rdir, "buffer_status.jsonl"))
    tf_rows = load_jsonl(os.path.join(rdir, "target_frame.jsonl"))
    npz_path = os.path.join(rdir, "rollout.npz")

    if not chunks:
        print("  [NO CHUNKS]")
        return

    c_t = np.array([c["t"] for c in chunks])
    c_anc = np.array([c["anchor_step"] for c in chunks])
    c_n = np.array([c["n_steps"] for c in chunks])
    dt_chunks = np.diff(c_t)
    strides = np.diff(c_anc)
    inferred_delays = 32 - c_n
    slice_err = strides - inferred_delays[:-1]

    print(f"  Chunks: count={len(chunks)}, dur={c_t[-1]-c_t[0]:.2f}s, dt p50={np.median(dt_chunks):.3f}s")
    print(f"  Chunk n_steps: p50={np.median(c_n):.1f} => delay_steps(32-n) p50={np.median(inferred_delays):.1f} | Anchor stride p50={np.median(strides):.1f} (min={strides.min()}, max={strides.max()})")
    print(f"  RTC slice mismatch (stride - delay): p50={np.median(slice_err):.1f} steps ({np.median(slice_err)*50:.0f}ms), frac >0: {100.0*np.mean(slice_err > 0):.1f}%")

    if buf:
        b_t = np.array([b["t"] for b in buf])
        b_d = np.array([b["depth"] for b in buf])
        b_dt = np.diff(b_t)
        ss = b_t > 2.0
        print(
            f"  Buffer status: {1.0/np.median(b_dt):.1f} Hz | depth(t>2s): "
            f"min={b_d[ss].min() if np.any(ss) else -1}, p50={np.median(b_d[ss]) if np.any(ss) else -1:.1f}, "
            f"starved(t>2s)={np.sum(b_d[ss]==0) if np.any(ss) else 0}/{np.sum(ss)}"
        )

    if tf_rows:
        tf_t = np.array([r["t"] for r in tf_rows])
        tf_p = np.array([r["pose"] for r in tf_rows])
        tf_dt = np.diff(tf_t)
        tf_dp = np.linalg.norm(np.diff(tf_p[:, :3], axis=0), axis=-1) * 1000.0
        print(
            f"  /target_frame: {1.0/np.median(tf_dt):.2f} Hz (dt p50={np.median(tf_dt)*1000:.2f}ms, "
            f"p95={np.percentile(tf_dt,95)*1000:.2f}ms, gaps>70ms={np.sum(tf_dt>0.070)}), "
            f"dups(<0.05mm)={np.sum(tf_dp<0.05)}/{len(tf_dp)}"
        )

    if not os.path.exists(npz_path):
        return

    d = np.load(npz_path, allow_pickle=True)
    js_t = d["js_t"]
    js_pos = d["js_pos"]
    jnames = [str(x) for x in d["joint_names"]]
    arm_idx = [jnames.index(n) for n in ARM_NAMES]
    js_dt = np.diff(js_t)
    step = max(1, int(round(len(js_t) / max(1, (js_t[-1] - js_t[0]) * 100.0))))
    ee_t = js_t[::step]
    q_arm = js_pos[::step][:, arm_idx]
    full_q = np.concatenate([q_arm, np.zeros((len(q_arm), 20), dtype=np.float32)], axis=1)
    ee_pos = np.array([compute_fk(chain, row)[:3] for row in full_q])
    print(f"  /joint_states: {1.0/np.median(js_dt):.1f} Hz | FK z: min={ee_pos[:,2].min()*1000:.1f}mm, max={ee_pos[:,2].max()*1000:.1f}mm")

    if tf_rows:
        ee_at_tf = np.column_stack([np.interp(tf_t, ee_t, ee_pos[:, i]) for i in range(3)])
        lag_vec = (tf_p[:, :3] - ee_at_tf) * 1000.0
        lag_norm = np.linalg.norm(lag_vec, axis=-1)
        ee_vel = np.gradient(ee_at_tf, tf_t, axis=0) * 1000.0
        ee_speed = np.linalg.norm(ee_vel, axis=-1)
        tf_vel = np.gradient(tf_p[:, :3], tf_t, axis=0) * 1000.0
        tf_speed = np.linalg.norm(tf_vel, axis=-1)

        ss_mask = (tf_t > 2.5) & (ee_speed > 15.0)
        if np.sum(ss_mask) > 10:
            k_eff = ee_speed[ss_mask] / np.maximum(lag_norm[ss_mask], 1.0)
            print(
                f"  Tracking (t>2.5s, v>15mm/s): lag p50={np.median(lag_norm[ss_mask]):.1f}mm "
                f"(p95={np.percentile(lag_norm[ss_mask],95):.1f}mm) | dz p50={np.median(lag_vec[ss_mask,2]):+.1f}mm | "
                f"spd {np.median(ee_speed[ss_mask]):.1f}/{np.median(tf_speed[ss_mask]):.1f}mm/s "
                f"(v/e={np.median(k_eff):.2f} 1/s)"
            )

    seam_jumps, seam_proj_v, old_lead_mm, new_lead_mm, speed_drop = [], [], [], [], []
    for i in range(1, len(chunks)):
        c_prev, c_curr = chunks[i - 1], chunks[i]
        if c_curr["t"] < 2.5:
            continue
        stride = c_curr["anchor_step"] - c_prev["anchor_step"]
        prev_acts = np.array(c_prev["actions"])[:, :3]
        curr_acts = np.array(c_curr["actions"])[:, :3]
        if not (0 <= stride < len(prev_acts)) or len(curr_acts) < 3:
            continue
        old_p, new_p = prev_acts[stride], curr_acts[0]
        v_chunk = prev_acts[min(len(prev_acts) - 1, stride + 2)] - prev_acts[max(0, stride - 2)]
        vn = np.linalg.norm(v_chunk)
        if vn < 0.004:
            continue
        v_hat = v_chunk / vn
        actual_p = np.array([np.interp(c_curr["t"], ee_t, ee_pos[:, j]) for j in range(3)])
        jump = (new_p - old_p) * 1000.0
        seam_jumps.append(np.linalg.norm(jump))
        seam_proj_v.append(float(np.dot(jump, v_hat)))
        old_lead_mm.append(float(np.dot((old_p - actual_p) * 1000.0, v_hat)))
        new_lead_mm.append(float(np.dot((new_p - actual_p) * 1000.0, v_hat)))
        if tf_rows:
            tc = c_curr["t"]
            m_pre = (tf_t >= tc - 0.15) & (tf_t <= tc)
            m_post = (tf_t >= tc + 0.05) & (tf_t <= tc + 0.25)
            if np.any(m_pre) and np.any(m_post):
                speed_drop.append(float(np.mean(ee_speed[m_post]) - np.mean(ee_speed[m_pre])))

    if seam_jumps:
        sp = np.array(seam_proj_v)
        print(
            f"  Seams (N={len(sp)}): proj p50={np.median(sp):+.1f}mm | pullback(<0)={100.0*np.mean(sp<0):.1f}% | "
            f"lead {np.median(old_lead_mm):+.1f}->{np.median(new_lead_mm):+.1f}mm"
            + (
                f" | ee_dv={np.median(speed_drop):+.1f}mm/s (slowing={100*np.mean(np.array(speed_drop)<0):.1f}%)"
                if speed_drop
                else ""
            )
        )


def main():
    chain = setup_kinematics()
    runs_root = "/ros2_ws/data/rollouts/runs"
    targets = [
        ("0014_abs_state+1_r000", f"{runs_root}/0014_abs_wrist_pc_e30/rollout_000"),
        ("0014_abs_state+1_r001", f"{runs_root}/0014_abs_wrist_pc_e30/rollout_001"),
        ("0014_abs_state+1_r004", f"{runs_root}/0014_abs_wrist_pc_e30/rollout_004"),
        ("0015_abs_recorded_r000", f"{runs_root}/0015_abs_wrist_pc_e70/rollout_000"),
        ("0022_rel_recorded_r000", f"{runs_root}/0022_rel_wrist_pc_statehist_e50/rollout_000"),
        ("hist_abs_state+1_r000", f"{runs_root}/foil_lifting_wrist_e40/rollout_000"),
        ("hist_rel_state+1_r000", f"{runs_root}/foil_lifting_relative_e40/rollout_000"),
        ("hist_rel_state+1_r001", f"{runs_root}/foil_lifting_relative_e40/rollout_001"),
    ]
    for label, path in targets:
        if os.path.isdir(path):
            analyze_rollout(chain, label, path)


if __name__ == "__main__":
    main()
