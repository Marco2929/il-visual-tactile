#!/usr/bin/env python3
"""Statistical analysis of Zarr datasets: step sizes, recorded MoveIt-Servo
actions vs state+k, phase-wise Z lead, and inverse-controller targets.

Run inside ros2_dev:
    /ros2_ws/venv/bin/python /ros2_ws/data/rollouts/analysis/investigations/rtc_fzi_sim/analyze_datasets.py
"""

import numpy as np
import zarr


def load_zarr(path):
    root = zarr.open(path, mode="r")
    state = root["state"][:]
    action = root["action"][:]
    ep_ends = root["meta/episode_ends"][:]
    attrs = dict(root.attrs)
    return state, action, ep_ends, attrs


def ep_slices(ep_ends):
    starts = np.concatenate([[0], ep_ends[:-1]])
    return list(zip(starts, ep_ends))


def quat_angle_deg(q1, q2):
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def stats(name, arr, unit):
    q = np.percentile(arr, [25, 50, 75, 90, 95, 99])
    print(
        f"  {name:28s}: mean={arr.mean():.2f} | p25={q[0]:.2f} p50={q[1]:.2f} "
        f"p75={q[2]:.2f} p90={q[3]:.2f} p95={q[4]:.2f} p99={q[5]:.2f} max={arr.max():.2f} {unit}"
    )


def main():
    base = "/ros2_ws/data/datasets/zarr_datasets"
    s_ns, a_ns, ends_ns, _ = load_zarr(f"{base}/foil_lifting_box.zarr")
    s_rec, a_rec, ends_rec, _ = load_zarr(f"{base}/foil_lifting_box_recorded_action.zarr")
    s_inv, a_inv, ends_inv, attrs_inv = load_zarr(f"{base}/foil_lifting_box_inv_ctrl.zarr")

    print("=== DATASET SHAPES & EPISODES ===")
    print(f"next_state (foil_lifting_box.zarr):          state={s_ns.shape}, action={a_ns.shape}, n_ep={len(ends_ns)}")
    print(f"recorded   (foil_lifting_box_recorded.zarr): state={s_rec.shape}, action={a_rec.shape}, n_ep={len(ends_rec)}")
    print(f"inv_ctrl   (foil_lifting_box_inv_ctrl.zarr): state={s_inv.shape}, action={a_inv.shape}, n_ep={len(ends_inv)}, attrs={attrs_inv}")

    errs_mid, errs_end = [], []
    for s0, s1 in ep_slices(ends_ns):
        errs_mid.append(np.max(np.abs(a_ns[s0 : s1 - 1] - s_ns[s0 + 1 : s1])))
        errs_end.append(np.max(np.abs(a_ns[s1 - 1] - s_ns[s1 - 1])))
    print("\n=== VERIFY next_state (state + 1) ===")
    print(f"Max |action[t] - state[t+1]| (t < end-1): {max(errs_mid):.8f}")
    print(f"Max |action[end-1] - state[end-1]| (repeat): {max(errs_end):.8f}")

    step_pos_mm, step_rot_deg, step_hand_deg, ep_lens = [], [], [], []
    for s0, s1 in ep_slices(ends_ns):
        ep_lens.append(s1 - s0)
        step_pos_mm.append(np.linalg.norm(np.diff(s_ns[s0:s1, :3], axis=0), axis=-1) * 1000.0)
        step_rot_deg.append(quat_angle_deg(s_ns[s0 : s1 - 1, 3:7], s_ns[s0 + 1 : s1, 3:7]))
        step_hand_deg.append(np.linalg.norm(np.diff(s_ns[s0:s1, 7:], axis=0), axis=-1))

    step_pos_mm = np.concatenate(step_pos_mm)
    step_rot_deg = np.concatenate(step_rot_deg)
    step_hand_deg = np.concatenate(step_hand_deg)
    moving = step_pos_mm > 1.0

    print(f"\n=== STATE STEP SIZES AT 20 Hz (N={len(step_pos_mm)} steps, {len(ep_lens)} eps, med len={np.median(ep_lens):.0f} frames = {np.median(ep_lens)/20:.1f}s) ===")
    stats("All steps |dp| (mm/step)", step_pos_mm, "mm")
    stats("All steps speed (mm/s)", step_pos_mm * 20.0, "mm/s")
    stats("Moving (>1mm) |dp|", step_pos_mm[moving], "mm")
    stats("Moving (>1mm) speed", step_pos_mm[moving] * 20.0, "mm/s")
    stats("All steps rot (deg/step)", step_rot_deg, "deg")
    stats("All steps hand L2 (deg)", step_hand_deg, "deg")

    print("\n=== RECORDED ACTION (MoveIt Servo /teleop/target_pose) vs state[t + k] ===")
    print("  k | lead(ms) | pos_err p50 (mm) | pos_err mean (mm) | pos_err p95 (mm) | dz mean (mm) | dz p05 (mm) | rot p50 (deg) | hand L2 p50 (deg)")
    for k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12]:
        pos_errs, dz_signed, rot_errs, hand_errs = [], [], [], []
        for s0, s1 in ep_slices(ends_rec):
            n = s1 - s0
            idx_t = np.arange(n)
            idx_tk = np.minimum(idx_t + k, n - 1)
            st_k = s_rec[s0 + idx_tk]
            ac_t = a_rec[s0 + idx_t]
            pos_errs.append(np.linalg.norm(ac_t[:, :3] - st_k[:, :3], axis=-1) * 1000.0)
            dz_signed.append((ac_t[:, 2] - st_k[:, 2]) * 1000.0)
            rot_errs.append(quat_angle_deg(ac_t[:, 3:7], st_k[:, 3:7]))
            hand_errs.append(np.linalg.norm(ac_t[:, 7:] - st_k[:, 7:], axis=-1))
        pe = np.concatenate(pos_errs)
        dz = np.concatenate(dz_signed)
        re = np.concatenate(rot_errs)
        he = np.concatenate(hand_errs)
        print(f" {k:2d} | {k*50:8d} | {np.median(pe):16.2f} | {pe.mean():17.2f} | {np.percentile(pe,95):16.2f} | {dz.mean():+12.2f} | {np.percentile(dz,5):+11.2f} | {np.median(re):13.2f} | {np.median(he):17.2f}")

    print("\n=== RECORDED ACTION - STATE[t] BY PHASE ===")
    phase_names = [
        "descending (vz<-20mm/s)",
        "near_bottom (z<=z_min+20mm)",
        "at_bottom (z<=z_min+5mm)",
        "lifting (vz>+20mm/s)",
    ]
    phases = {n: [] for n in phase_names}
    phases_lead = {n: [] for n in phase_names}
    for s0, s1 in ep_slices(ends_rec):
        st, ac = s_rec[s0:s1], a_rec[s0:s1]
        z = st[:, 2]
        z_min = z.min()
        vz = np.gradient(z) * 20.0
        v3 = np.gradient(st[:, :3], axis=0) * 20.0
        vnorm = np.linalg.norm(v3, axis=-1)
        diff = (ac[:, :3] - st[:, :3]) * 1000.0
        dz = diff[:, 2]
        dnorm = np.linalg.norm(diff, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            proj_steps = np.where(
                vnorm > 0.02,
                np.sum((ac[:, :3] - st[:, :3]) * (v3 / np.maximum(vnorm[:, None], 1e-6)), axis=-1)
                / (vnorm / 20.0),
                np.nan,
            )
        masks = {
            "descending (vz<-20mm/s)": vz < -0.02,
            "near_bottom (z<=z_min+20mm)": z <= (z_min + 0.020),
            "at_bottom (z<=z_min+5mm)": z <= (z_min + 0.005),
            "lifting (vz>+20mm/s)": vz > 0.02,
        }
        for name, m in masks.items():
            if np.any(m):
                phases[name].append(np.column_stack([dnorm[m], dz[m]]))
                phases_lead[name].append(proj_steps[m])

    for name in phase_names:
        arr = np.concatenate(phases[name], axis=0)
        ls = np.concatenate(phases_lead[name])
        ls = ls[np.isfinite(ls)]
        dnorm, dz = arr[:, 0], arr[:, 1]
        print(
            f"  {name:28s} (N={len(dnorm):5d}): |a-s| p50={np.median(dnorm):5.1f}mm p95={np.percentile(dnorm,95):5.1f}mm | "
            f"dz(a-s) p05={np.percentile(dz,5):+6.1f}mm p50={np.median(dz):+6.1f}mm p95={np.percentile(dz,95):+6.1f}mm | "
            f"lead_steps p50={np.median(ls) if len(ls) else float('nan'):.2f}"
        )

    print("\n=== INSPECT foil_lifting_box_inv_ctrl.zarr ===")
    stats("inv_ctrl |a_inv - s| (mm)", np.linalg.norm((a_inv[:, :3] - s_inv[:, :3]) * 1000.0, axis=-1), "mm")
    stats("recorded |a_rec - s| (mm)", np.linalg.norm((a_rec[:, :3] - s_rec[:, :3]) * 1000.0, axis=-1), "mm")
    stats("next_st  |a_ns  - s| (mm)", np.linalg.norm((a_ns[:, :3] - s_ns[:, :3]) * 1000.0, axis=-1), "mm")


if __name__ == "__main__":
    main()
