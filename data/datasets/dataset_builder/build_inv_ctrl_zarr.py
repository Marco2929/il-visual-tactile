#!/usr/bin/env python3
"""Build a smoothed Inverse-Controller Zarr dataset for the FZI cartesian_motion_controller.

Given a source ManiFlow Zarr dataset (with `state`, `action`, `meta/episode_ends`,
and observation arrays), creates a new Zarr store where:
  - Arm position target:  x_tgt[t] = x[t] + v_smooth[t] / k_trans
  - Arm rotation target:  R_tgt[t] = exp(clamp(w_smooth[t] / k_rot)) @ R[t]
  - Hand target:          kept from source `action[t, 7:15]` (recorded hand command)

All unchanged observation arrays (`point_cloud`, `wrist_rgb`, `front_rgb`, `state`,
`grasp_state`, `progress`, `wrist_dinov3_tokens`, `meta`) are hard-linked so the
dataset builds in ~2 seconds with negligible disk overhead.
"""

import argparse
import json
import os
import pathlib
import shutil
import numpy as np
import zarr
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def _link_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Recursively hard-link files from src into dst (falling back to copy if cross-device)."""
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel = pathlib.Path(root).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (dst / rel / d).mkdir(parents=True, exist_ok=True)
        for f in files:
            sf = pathlib.Path(root) / f
            df = dst / rel / f
            if df.exists():
                df.unlink()
            try:
                os.link(sf, df)
            except OSError:
                shutil.copy2(sf, df)


def compute_inv_ctrl_episode(
    ep_state: np.ndarray,
    ep_hand_action: np.ndarray,
    dt: float = 0.05,
    k_trans: float = 2.0,
    k_rot: float = 0.70,
    savgol_win: int = 7,
    max_pos_lead_m: float = 0.08,
    max_rot_lead_rad: float = 0.35,
) -> np.ndarray:
    """Compute smoothed inverse-controller 15D actions for one episode."""
    L = len(ep_state)
    pos = ep_state[:, 0:3].astype(np.float64)
    quat = ep_state[:, 3:7].astype(np.float64).copy()

    # Normalize & sign-unwrap quaternions along episode
    qn = np.linalg.norm(quat, axis=1, keepdims=True)
    qn[qn < 1e-9] = 1.0
    quat /= qn
    for i in range(1, L):
        if float(np.dot(quat[i], quat[i - 1])) < 0.0:
            quat[i] = -quat[i]

    # 1. Smoothed translational velocity
    win = min(savgol_win, L if L % 2 == 1 else L - 1)
    if win >= 5:
        vel = savgol_filter(pos, window_length=win, polyorder=2, deriv=1, delta=dt, axis=0)
    elif L >= 2:
        vel = np.gradient(pos, dt, axis=0)
    else:
        vel = np.zeros_like(pos)

    pos_lead = vel / float(k_trans)
    lead_norm = np.linalg.norm(pos_lead, axis=1, keepdims=True)
    scale = np.where(lead_norm > max_pos_lead_m, max_pos_lead_m / np.maximum(lead_norm, 1e-9), 1.0)
    tgt_pos = pos + pos_lead * scale

    # 2. Smoothed rotational velocity (world-frame angular velocity via log-map)
    rots = Rotation.from_quat(quat)  # scipy uses xyzw (same as ManiFlow/ROS)
    if L >= 2:
        rel_rots = rots[1:] * rots[:-1].inv()
        omega_mid = rel_rots.as_rotvec() / dt  # (L-1, 3)
        omega = np.zeros((L, 3), dtype=np.float64)
        omega[0] = omega_mid[0]
        omega[-1] = omega_mid[-1]
        if L > 2:
            omega[1:-1] = 0.5 * (omega_mid[:-1] + omega_mid[1:])
        if win >= 5:
            omega = savgol_filter(omega, window_length=win, polyorder=2, deriv=0, axis=0)
    else:
        omega = np.zeros((L, 3), dtype=np.float64)

    rot_lead = omega / float(k_rot)
    rot_norm = np.linalg.norm(rot_lead, axis=1, keepdims=True)
    r_scale = np.where(rot_norm > max_rot_lead_rad, max_rot_lead_rad / np.maximum(rot_norm, 1e-9), 1.0)
    rot_lead = rot_lead * r_scale

    tgt_rots = Rotation.from_rotvec(rot_lead) * rots
    tgt_quat = tgt_rots.as_quat()  # xyzw
    # Keep hemisphere aligned with state[t] quaternion
    dots = np.sum(tgt_quat * quat, axis=1)
    tgt_quat[dots < 0.0] *= -1.0
    tqn = np.linalg.norm(tgt_quat, axis=1, keepdims=True)
    tqn[tqn < 1e-9] = 1.0
    tgt_quat /= tqn

    out = np.empty((L, 15), dtype=np.float32)
    out[:, 0:3] = tgt_pos.astype(np.float32)
    out[:, 3:7] = tgt_quat.astype(np.float32)
    out[:, 7:15] = ep_hand_action.astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build smoothed FZI inverse-controller Zarr dataset")
    ap.add_argument(
        "--src",
        default="/ros2_ws/data/datasets/zarr_datasets/foil_lifting_box_recorded_action.zarr",
        help="Source Zarr store (must contain state, action, meta/episode_ends)",
    )
    ap.add_argument(
        "--dst",
        default="/ros2_ws/data/datasets/zarr_datasets/foil_lifting_box_inv_ctrl_k20.zarr",
        help="Output Zarr store path",
    )
    ap.add_argument("--k-trans", type=float, default=2.0, help="Inverse controller translational gain (1/s)")
    ap.add_argument("--k-rot", type=float, default=0.70, help="Inverse controller rotational gain (1/s)")
    ap.add_argument("--savgol-win", type=int, default=7, help="Savitzky-Golay smoothing window (odd int)")
    ap.add_argument("--dt", type=float, default=0.05, help="Control timestep in seconds (default 0.05 = 20 Hz)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite dst if it exists")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    if not src.is_dir():
        raise SystemExit(f"Source zarr not found: {src}")
    if dst.exists():
        if not args.overwrite:
            raise SystemExit(f"Destination already exists (pass --overwrite): {dst}")
        shutil.rmtree(dst)

    print(f"[build_inv_ctrl] src={src.name} -> dst={dst.name} (k_trans={args.k_trans}, k_rot={args.k_rot}, win={args.savgol_win})")

    # Hard-link all observation / metadata subtrees except action & .zattrs
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name in ("action", ".zattrs"):
            continue
        if item.is_dir():
            _link_tree(item, dst / item.name)
        else:
            try:
                os.link(item, dst / item.name)
            except OSError:
                shutil.copy2(item, dst / item.name)

    z_src = zarr.open(str(src), mode="r")
    state = np.asarray(z_src["state"][:], dtype=np.float32)
    src_action = np.asarray(z_src["action"][:], dtype=np.float32)
    ep_ends = np.asarray(z_src["meta/episode_ends"][:], dtype=int)
    ep_starts = np.concatenate([[0], ep_ends[:-1]])

    new_action = np.empty_like(src_action)
    for s0, s1 in zip(ep_starts, ep_ends):
        new_action[s0:s1] = compute_inv_ctrl_episode(
            state[s0:s1],
            src_action[s0:s1, 7:15],
            dt=args.dt,
            k_trans=args.k_trans,
            k_rot=args.k_rot,
            savgol_win=args.savgol_win,
        )

    assert np.isfinite(new_action).all(), "Non-finite values in generated action!"
    qn = np.linalg.norm(new_action[:, 3:7], axis=1)
    assert float(qn.min()) > 0.999 and float(qn.max()) < 1.001, f"Bad quat norm range: {qn.min()}..{qn.max()}"

    # Write action array with identical chunks/compressor to source
    src_act_arr = z_src["action"]
    z_dst = zarr.open(str(dst), mode="a")
    z_dst.create_dataset(
        "action",
        data=new_action,
        chunks=src_act_arr.chunks,
        dtype=src_act_arr.dtype,
        compressor=src_act_arr.compressor,
        overwrite=True,
    )
    z_dst.attrs.update({
        "action_type": "inverse_controller",
        "k_trans": float(args.k_trans),
        "k_rot": float(args.k_rot),
        "savgol_window": int(args.savgol_win),
        "hand_action_source": "recorded (hand_action[t])",
        "source_zarr": src.name,
    })

    # Verify stats
    pos_off = np.linalg.norm(new_action[:, :3] - state[:, :3], axis=1) * 1000.0
    z_off = (new_action[:, 2] - state[:, 2]) * 1000.0
    rot_rel = Rotation.from_quat(new_action[:, 3:7]) * Rotation.from_quat(state[:, 3:7]).inv()
    rot_deg = np.degrees(rot_rel.magnitude())
    print(
        f"[build_inv_ctrl] DONE {len(new_action)} frames ({len(ep_ends)} ep) | "
        f"pos_offset p50={np.median(pos_off):.1f}mm p95={np.percentile(pos_off, 95):.1f}mm | "
        f"z_offset p05={np.percentile(z_off, 5):+.1f}mm p50={np.median(z_off):+.1f}mm p95={np.percentile(z_off, 95):+.1f}mm | "
        f"rot_offset p50={np.median(rot_deg):.1f}° p95={np.percentile(rot_deg, 95):.1f}°"
    )


if __name__ == "__main__":
    main()
