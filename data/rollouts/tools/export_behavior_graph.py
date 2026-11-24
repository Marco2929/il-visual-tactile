#!/usr/bin/env python3
"""Export logged real-robot rollouts to the canonical Behavior Graphs layout
and optionally build Behavior Graph pipeline artifacts.

Reads hardware rollout groups from `data/rollouts/runs/<group>/` (created by
`log_rollout.py` and annotated via `annotate_rollouts.py` / Operate Cockpit)
and writes the canonical trajectory layout expected by
`third_party/behavior_graphs`:

    data/rollouts/behavior_graphs/
      rollouts/<group>/
        episodes/metadata.yaml
        observations/state.npz            # (total_steps, 33) float32
        actions.npz                       # (total_steps, 27) float32
        policy_embeddings/<layer>.npz     # (total_steps, D) float32 (if logged)
        media/wrist/ep0000_success.mp4    # H.264 wrist camera clips
      runs/<group>/<run_tag>/             # Behavior Graph pipeline artifacts

Usage (run with the behavior_graphs venv):
    third_party/behavior_graphs/.venv/bin/python \
        data/rollouts/tools/export_behavior_graph.py \
        --group foil_lifting_relative_e40 --build

    # Export & build with frozen DINOv2 patch features (no policy embeddings needed)
    third_party/behavior_graphs/.venv/bin/python \
        data/rollouts/tools/export_behavior_graph.py \
        --group foil_lifting_relative_e40 --build --feature-mode dino_patch --k 8
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ROLLOUTS_TOOLS_DIR = pathlib.Path(__file__).resolve().parent
ROLLOUTS_ROOT = ROLLOUTS_TOOLS_DIR.parent
DEFAULT_RUNS_SRC = ROLLOUTS_ROOT / "runs"
DEFAULT_BG_DATA_ROOT = ROLLOUTS_ROOT / "behavior_graphs"
BG_REPO_DIR = REPO_ROOT / "third_party" / "behavior_graphs"
BG_VENV_PYTHON = BG_REPO_DIR / ".venv" / "bin" / "python"

# Import existing rollout loader & MCAP wrist decoder (no ROS dependency)
if str(ROLLOUTS_ROOT) not in sys.path:
    sys.path.insert(0, str(ROLLOUTS_ROOT))
from viz import wrist as wrist_reader  # noqa: E402
from viz.data import Rollout  # noqa: E402


def _nearest_indices(src_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    """For each timestamp in target_t, return the index of the closest sample in src_t."""
    if len(src_t) == 0:
        return np.zeros(len(target_t), dtype=np.int64)
    idx = np.searchsorted(src_t, target_t, side="left")
    idx = np.clip(idx, 0, len(src_t) - 1)
    prev = np.clip(idx - 1, 0, len(src_t) - 1)
    choose_prev = np.abs(src_t[prev] - target_t) < np.abs(src_t[idx] - target_t)
    return np.where(choose_prev, prev, idx)


def _outcome_to_success(outcome: dict[str, Any], partial_as_success: bool = False) -> bool | None:
    """Map rollout outcome.json verdict/success to Behavior Graphs boolean | None."""
    if not outcome:
        return None
    verdict = str(outcome.get("verdict") or "").strip().lower()
    if verdict == "success":
        return True
    if verdict == "fail":
        return False
    if verdict == "partial":
        return True if partial_as_success else False
    if verdict == "invalid":
        return None
    val = outcome.get("success")
    if isinstance(val, bool):
        return val
    return None


def _encode_wrist_mp4(
    rollout_dir: pathlib.Path,
    started_unix: float,
    out_mp4: pathlib.Path,
    *,
    video_fps: float = 15.0,
    max_width: int = 480,
    crf: int = 26,
    overwrite: bool = False,
) -> tuple[bool, str]:
    """Stream wrist_bag/*.mcap frames into a compact H.264 MP4 with +faststart."""
    if out_mp4.is_file() and out_mp4.stat().st_size > 1024 and not overwrite:
        return True, "cached"

    bag = wrist_reader.bag_path(rollout_dir)
    if bag is None:
        return False, "no wrist_bag"

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "ffmpeg not found on PATH"

    # Estimate source bag rate to decimate cleanly to ~video_fps without loading
    # all uncompressed RGB frames into RAM.
    bag_meta_path = bag / "metadata.yaml"
    src_fps = 30.0
    if bag_meta_path.is_file():
        try:
            bm = yaml.safe_load(bag_meta_path.read_text(encoding="utf-8"))
            info = bm.get("rosbag2_bagfile_information", {})
            dur_ns = float(info.get("duration", {}).get("nanoseconds", 0))
            cnt = float(info.get("message_count", 0))
            if dur_ns > 0 and cnt > 1:
                src_fps = cnt / (dur_ns * 1e-9)
        except Exception:
            pass
    stride = max(1, int(round(src_fps / max(video_fps, 1.0))))
    eff_fps = max(1.0, src_fps / stride)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")

    # Select first working MCAP reader from viz.wrist
    last_err = "no reader succeeded"
    for reader_name, reader_fn in wrist_reader.READERS:
        proc = None
        written = 0
        try:
            frame_idx = 0
            for _t_ns, rec in reader_fn(bag, wrist_reader.WRIST_TOPIC):
                if frame_idx % stride != 0:
                    frame_idx += 1
                    continue
                frame_idx += 1
                rgb = wrist_reader._decode_image(
                    rec["width"], rec["height"], rec["encoding"], rec["step"], rec["data"]
                )
                if rgb is None:
                    continue
                h, w, _ = rgb.shape
                if proc is None:
                    vf = (
                        f"scale='min({int(max_width)},iw)':-2"
                        if max_width and w > max_width
                        else "scale=trunc(iw/2)*2:trunc(ih/2)*2"
                    )
                    cmd = [
                        ffmpeg_bin,
                        "-y",
                        "-loglevel", "error",
                        "-f", "rawvideo",
                        "-vcodec", "rawvideo",
                        "-pix_fmt", "rgb24",
                        "-s", f"{w}x{h}",
                        "-r", f"{eff_fps:.3f}",
                        "-i", "-",
                        "-vf", vf,
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-crf", str(int(crf)),
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        str(tmp_mp4),
                    ]
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                assert proc.stdin is not None
                proc.stdin.write(rgb.tobytes())
                written += 1

            if proc is not None:
                assert proc.stdin is not None
                proc.stdin.close()
                stderr_out = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"ffmpeg exited {rc}: {stderr_out[:300]}")
            if written == 0:
                last_err = f"{reader_name}: 0 frames decoded"
                if tmp_mp4.exists():
                    tmp_mp4.unlink()
                continue

            tmp_mp4.replace(out_mp4)
            return True, f"{written} frames ({eff_fps:.1f} fps via {reader_name})"
        except ImportError as e:
            last_err = f"{reader_name}: missing {e.name}"
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            continue
        except Exception as e:
            last_err = f"{reader_name}: {e}"
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            if tmp_mp4.exists():
                tmp_mp4.unlink()
            continue

    return False, last_err


def _rollout_sort_key(p: pathlib.Path) -> tuple[int, str]:
    try:
        return (int(p.name.split("_")[-1]), p.name)
    except ValueError:
        return (10**9, p.name)


def export_group(
    group: str,
    *,
    runs_src: pathlib.Path = DEFAULT_RUNS_SRC,
    bg_data_root: pathlib.Path = DEFAULT_BG_DATA_ROOT,
    sample_hz: float = 5.0,
    video_fps: float = 15.0,
    max_width: int = 480,
    crf: int = 26,
    export_video: bool = True,
    include_invalid: bool = False,
    partial_as_success: bool = False,
    overwrite_video: bool = False,
) -> dict[str, Any]:
    """Export one rollout group into `<bg_data_root>/rollouts/<group>/`."""
    src_dir = runs_src / group
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Rollout group directory not found: {src_dir}")

    out_dir = bg_data_root / "rollouts" / group
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "observations").mkdir(parents=True, exist_ok=True)
    if export_video:
        (out_dir / "media" / "wrist").mkdir(parents=True, exist_ok=True)

    rollout_dirs = sorted(
        [d for d in src_dir.iterdir() if d.is_dir() and d.name.startswith("rollout_")],
        key=_rollout_sort_key,
    )
    if not rollout_dirs:
        raise RuntimeError(f"No rollout_* directories found in {src_dir}")

    # Load all valid rollouts first
    loaded: list[tuple[Rollout, bool | None, dict[str, np.ndarray] | None]] = []
    skipped: list[tuple[str, str]] = []
    for rdir in rollout_dirs:
        r = Rollout(rdir)
        if not r.ok:
            skipped.append((rdir.name, f"load error: {r.error}"))
            continue
        verdict = str(r.outcome.get("verdict") or "").strip().lower()
        if verdict == "invalid" and not include_invalid:
            skipped.append((rdir.name, "verdict=invalid"))
            continue
        success = _outcome_to_success(r.outcome, partial_as_success=partial_as_success)

        emb_dict: dict[str, np.ndarray] | None = None
        emb_file = rdir / "embeddings.npz"
        if emb_file.is_file():
            try:
                ez = np.load(emb_file)
                if "emb_t" in ez and len(ez["emb_t"]) >= 2:
                    emb_dict = {k: np.asarray(ez[k]) for k in ez.files}
            except Exception as e:
                print(f"  [warn] {rdir.name}: failed reading embeddings.npz ({e})")
        loaded.append((r, success, emb_dict))

    if not loaded:
        raise RuntimeError(f"No usable rollouts in {src_dir} (skipped {len(skipped)})")

    # Determine which online policy embedding layers exist across ALL exported episodes
    common_emb_layers: list[str] = []
    if all(emb is not None for _, _, emb in loaded):
        layer_sets = [
            {k for k in emb.keys() if k not in ("emb_t", "emb_anchors")}
            for _, _, emb in loaded
            if emb is not None
        ]
        if layer_sets:
            common_emb_layers = sorted(set.intersection(*layer_sets))

    episodes_meta: list[dict[str, Any]] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_embs: dict[str, list[np.ndarray]] = {k: [] for k in common_emb_layers}
    videos_written = 0
    videos_failed = 0

    print(
        f"[export] {group}: {len(loaded)} rollouts "
        f"(skipped {len(skipped)}), online embedding layers={common_emb_layers or 'none'}"
    )

    for ep_idx, (r, success, emb_dict) in enumerate(loaded):
        # Choose per-episode sample timestamps:
        # - If online embeddings are present for all episodes, align 1:1 to emb_t
        # - Otherwise resample uniformly across the rollout duration at sample_hz
        dur_s = float(r.summary.get("duration_s") or (r.js_t[-1] if len(r.js_t) else 0.0))
        if common_emb_layers and emb_dict is not None:
            t_grid = np.asarray(emb_dict["emb_t"], dtype=np.float64)
        else:
            t_start = float(r.js_t[0]) if len(r.js_t) else 0.0
            t_end = max(dur_s, float(r.js_t[-1]) if len(r.js_t) else t_start)
            n_steps = max(2, int(round((t_end - t_start) * sample_hz)) + 1)
            t_grid = np.linspace(t_start, t_end, n_steps, dtype=np.float64)

        T = int(len(t_grid))

        # Resample robot proprioception onto t_grid:
        # [js_arm (6 rad), exec_hand (20 rad), ee_pose (7)] -> (T, 33) float32
        js_idx = _nearest_indices(r.js_t, t_grid)
        arm = r.js_arm[js_idx].astype(np.float32)
        hand_rad = np.radians(r.exec_hand[js_idx]).astype(np.float32)

        cmd_idx = _nearest_indices(r.cmd_t, t_grid)
        cmd_pose = r.cmd_pose[cmd_idx].astype(np.float32)
        cmd_hand = r.cmd_hand[cmd_idx].astype(np.float32)

        if r.has_target and len(r.tf_t) > 0:
            tf_idx = _nearest_indices(r.tf_t, t_grid)
            ee_pose = r.tf_pose[tf_idx].astype(np.float32)
        else:
            ee_pose = cmd_pose

        state = np.concatenate([arm, hand_rad, ee_pose], axis=-1)
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        actions = np.concatenate([cmd_pose, cmd_hand], axis=-1)
        actions = np.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        all_states.append(state)
        all_actions.append(actions)

        for layer in common_emb_layers:
            assert emb_dict is not None
            arr = np.asarray(emb_dict[layer], dtype=np.float32)
            all_embs[layer].append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))

        # Video export (media/wrist/ep0000_success.mp4)
        tag = "success" if success is True else ("failure" if success is False else "unknown")
        if export_video:
            mp4_path = out_dir / "media" / "wrist" / f"ep{ep_idx:04d}_{tag}.mp4"
            # Remove stale differently-tagged clip for same ep_idx if outcome changed
            for old_clip in (out_dir / "media" / "wrist").glob(f"ep{ep_idx:04d}_*.mp4"):
                if old_clip != mp4_path:
                    old_clip.unlink(missing_ok=True)
            started_unix = float(r.meta.get("started_unix") or 0.0)
            ok_vid, vid_note = _encode_wrist_mp4(
                r.path,
                started_unix,
                mp4_path,
                video_fps=video_fps,
                max_width=max_width,
                crf=crf,
                overwrite=overwrite_video,
            )
            if ok_vid:
                videos_written += 1
            else:
                videos_failed += 1
                print(f"  [warn] {r.name} video skipped: {vid_note}")

        ep_entry: dict[str, Any] = {
            "index": ep_idx,
            "length": T,
            "success": success,
            "rollout_name": r.name,
            "verdict": r.outcome.get("verdict") or "unlabelled",
            "duration_s": round(dur_s, 3),
        }
        for k in ("failure_mode", "conditions", "comment"):
            v = r.outcome.get(k)
            if v:
                ep_entry[k] = str(v)
        for k in ("start_position", "start_height", "part", "foil_layer", "scene", "checkpoint"):
            v = r.meta.get(k)
            if v:
                ep_entry[k] = str(v)
        episodes_meta.append(ep_entry)

    # Write observations/state.npz & actions.npz
    state_concat = np.concatenate(all_states, axis=0)
    actions_concat = np.concatenate(all_actions, axis=0)
    np.savez_compressed(out_dir / "observations" / "state.npz", observations=state_concat)
    np.savez_compressed(out_dir / "actions.npz", actions=actions_concat)

    # Write online policy embeddings if available across all episodes
    if common_emb_layers:
        emb_dir = out_dir / "policy_embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        for layer in common_emb_layers:
            emb_concat = np.concatenate(all_embs[layer], axis=0).astype(np.float32)
            np.savez_compressed(emb_dir / f"{layer}.npz", embeddings=emb_concat)

    # Write episodes/metadata.yaml
    meta_doc = {
        "source": {
            "kind": "maniflow_real_robot",
            "group": group,
            "source_dir": str(src_dir),
            "rate_hz": float(sample_hz),
            "state_dim": int(state_concat.shape[1]),
            "action_dim": int(actions_concat.shape[1]),
            "online_embedding_layers": common_emb_layers,
        },
        "episodes": episodes_meta,
    }
    (out_dir / "episodes" / "metadata.yaml").write_text(
        yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8"
    )

    n_succ = sum(1 for e in episodes_meta if e["success"] is True)
    n_fail = sum(1 for e in episodes_meta if e["success"] is False)
    n_unk = sum(1 for e in episodes_meta if e["success"] is None)
    print(
        f"[export] done -> {out_dir}\n"
        f"         episodes={len(episodes_meta)} (success={n_succ}, fail={n_fail}, unknown={n_unk}), "
        f"total_steps={state_concat.shape[0]}, videos={videos_written}/{len(episodes_meta)}"
    )
    return {
        "group": group,
        "out_dir": str(out_dir),
        "episodes": len(episodes_meta),
        "success": n_succ,
        "fail": n_fail,
        "unknown": n_unk,
        "total_steps": int(state_concat.shape[0]),
        "videos": videos_written,
        "videos_failed": videos_failed,
        "online_layers": common_emb_layers,
        "skipped": skipped,
    }


def _select_feature_mode(
    rollout_dir: pathlib.Path,
    requested_mode: str,
    requested_layer: str | None,
) -> tuple[str, list[str]]:
    """Resolve feature mode + hydra overrides for `behavior_graphs.pipeline.run`."""
    emb_dir = rollout_dir / "policy_embeddings"
    available_layers = sorted(p.stem for p in emb_dir.glob("*.npz")) if emb_dir.is_dir() else []
    media_wrist = rollout_dir / "media" / "wrist"
    has_videos = media_wrist.is_dir() and any(media_wrist.glob("*.mp4"))

    mode = requested_mode
    if mode == "auto":
        has_dino_deps = (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )
        if "dit_last_hidden" in available_layers:
            mode = "policy_embedding"
            requested_layer = requested_layer or "dit_last_hidden"
        elif available_layers:
            mode = "policy_embedding"
            requested_layer = requested_layer or available_layers[0]
        elif has_videos and has_dino_deps:
            mode = "dino_patch"
        else:
            mode = "state_action"

    if mode == "policy_embedding":
        layer = requested_layer or (
            "dit_last_hidden" if "dit_last_hidden" in available_layers
            else (available_layers[0] if available_layers else None)
        )
        if not layer:
            raise RuntimeError(
                f"feature-mode=policy_embedding requested, but no layers found in {emb_dir}. "
                f"Use --feature-mode dino_patch or state_action for legacy rollouts."
            )
        return f"emb_{layer}", [
            "pipeline/features@features=policy_embedding",
            f"features.layer={layer}",
        ]
    if mode == "dino_patch":
        if not has_videos:
            raise RuntimeError(f"feature-mode=dino_patch requires MP4 videos under {media_wrist}")
        return "dino_patch", ["pipeline/features@features=dino_patch"]
    if mode == "dino_pooled":
        if not has_videos:
            raise RuntimeError(f"feature-mode=dino_pooled requires MP4 videos under {media_wrist}")
        return "dino_pooled", ["pipeline/features@features=dino_pooled"]
    if mode == "state":
        return "state", ["pipeline/features@features=state"]
    if mode == "state_action":
        return "state_action", ["pipeline/features@features=state_action"]
    raise ValueError(f"Unknown feature mode: {mode!r}")


def build_graph(
    group: str,
    *,
    bg_data_root: pathlib.Path = DEFAULT_BG_DATA_ROOT,
    feature_mode: str = "auto",
    layer: str | None = None,
    k: int = 8,
    window_width: int = 5,
    window_stride: int = 2,
    episode_norm: str = "none",
    n_neighbors: int = 15,
    sticky_lambda: float = 2.0,
    bake_dino_layer: bool = True,
) -> pathlib.Path:
    """Run `behavior_graphs.pipeline.run` and save artifacts under `<bg_data_root>/runs/<group>/<tag>`."""
    python_bin = str(BG_VENV_PYTHON) if BG_VENV_PYTHON.is_file() else sys.executable
    rollout_dir = bg_data_root / "rollouts" / group
    if not (rollout_dir / "episodes" / "metadata.yaml").is_file():
        raise FileNotFoundError(f"Exported rollout collection not found at {rollout_dir}")

    tag_prefix, feat_overrides = _select_feature_mode(rollout_dir, feature_mode, layer)

    env = os.environ.copy()
    env["DATA_PATH"] = str(bg_data_root)
    env["PYTHONPATH"] = f"{BG_REPO_DIR / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    # If using dino_patch / dino_pooled and bake_dino_layer is True, also materialize
    # it into policy_embeddings/<mode>.npz once so subsequent K-sweeps & demo pickers
    # need zero GPU time.
    if bake_dino_layer and tag_prefix in ("dino_patch", "dino_pooled"):
        baked_npz = rollout_dir / "policy_embeddings" / f"{tag_prefix}.npz"
        if not baked_npz.is_file():
            print(f"[build] Baking {tag_prefix} features into {baked_npz} (one-time GPU pass)...")
            extract_cmd = [
                python_bin,
                str(BG_REPO_DIR / "scripts" / "utils" / "extract_video_features.py"),
                f"rollout_dir={rollout_dir}",
                f"pipeline/features@features={tag_prefix}",
                f"layer={tag_prefix}",
            ]
            subprocess.run(extract_cmd, cwd=str(BG_REPO_DIR), env=env, check=True)
        feat_overrides = [
            "pipeline/features@features=policy_embedding",
            f"features.layer={tag_prefix}",
        ]

    run_tag = f"{tag_prefix}_k{int(k)}_w{int(window_width)}"
    run_out_dir = bg_data_root / "runs" / group / run_tag

    cmd = [
        python_bin,
        "-m", "behavior_graphs.pipeline.run",
        f"rollout_dir={rollout_dir}",
        f"hydra.run.dir={run_out_dir}",
        f"episode_norm={episode_norm}",
        f"windowing.width={int(window_width)}",
        f"windowing.stride={int(window_stride)}",
        f"reduction.n_neighbors={int(n_neighbors)}",
        f"clustering.n_clusters={int(k)}",
        "graph.smoothing=sticky",
        f"graph.sticky_lambda={float(sticky_lambda)}",
        *feat_overrides,
    ]
    print(f"[build] Running Behavior Graph pipeline -> {run_out_dir}")
    print(f"        cmd: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(BG_REPO_DIR), env=env, check=True)
    print(f"[build] Behavior Graph ready: {run_out_dir}")
    return run_out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", default=None, help="Rollout group under data/rollouts/runs/")
    ap.add_argument("--all", action="store_true", help="Export all rollout groups")
    ap.add_argument("--runs-src", type=pathlib.Path, default=DEFAULT_RUNS_SRC)
    ap.add_argument("--out-root", type=pathlib.Path, default=DEFAULT_BG_DATA_ROOT)
    ap.add_argument("--sample-hz", type=float, default=5.0,
                    help="Resampling rate (Hz) when online embeddings are absent (default: 5.0)")
    ap.add_argument("--video-fps", type=float, default=15.0,
                    help="Target FPS for exported wrist MP4s (default: 15.0)")
    ap.add_argument("--max-width", type=int, default=480,
                    help="Max video width in px for wrist MP4s (default: 480)")
    ap.add_argument("--crf", type=int, default=26, help="x264 CRF quality (default: 26)")
    ap.add_argument("--no-video", action="store_true", help="Skip decoding wrist_bag to MP4")
    ap.add_argument("--overwrite-video", action="store_true", help="Re-encode existing MP4 clips")
    ap.add_argument("--include-invalid", action="store_true",
                    help="Include rollouts labelled verdict=invalid")
    ap.add_argument("--partial-as-success", action="store_true",
                    help="Count verdict=partial as success=true (default: false)")
    ap.add_argument("--build", action="store_true",
                    help="Run behavior_graphs.pipeline.run after exporting")
    ap.add_argument("--feature-mode", default="auto",
                    choices=("auto", "policy_embedding", "dino_patch", "dino_pooled", "state", "state_action"),
                    help="Feature source for graph construction (default: auto)")
    ap.add_argument("--layer", default=None,
                    help="Specific policy_embeddings layer name (e.g. dit_last_hidden, cond_context)")
    ap.add_argument("--k", type=int, default=8, help="Number of behavior clusters K (default: 8)")
    ap.add_argument("--window-width", type=int, default=5, help="Sliding window width (default: 5)")
    ap.add_argument("--window-stride", type=int, default=2, help="Sliding window stride (default: 2)")
    ap.add_argument("--n-neighbors", type=int, default=15, help="UMAP n_neighbors (default: 15)")
    ap.add_argument("--episode-norm", default="none",
                    choices=("none", "episode_center", "episode_zscore", "episode_rank"))
    ap.add_argument("--sticky-lambda", type=float, default=2.0)
    args = ap.parse_args()

    if args.all:
        groups = sorted(
            d.name for d in args.runs_src.iterdir()
            if d.is_dir() and any(c.is_dir() and c.name.startswith("rollout_") for c in d.iterdir())
        )
    elif args.group:
        groups = [args.group]
    else:
        ap.error("Provide --group <name> or --all")

    for g in groups:
        export_group(
            g,
            runs_src=args.runs_src,
            bg_data_root=args.out_root,
            sample_hz=args.sample_hz,
            video_fps=args.video_fps,
            max_width=args.max_width,
            crf=args.crf,
            export_video=not args.no_video,
            include_invalid=args.include_invalid,
            partial_as_success=args.partial_as_success,
            overwrite_video=args.overwrite_video,
        )
        if args.build:
            build_graph(
                g,
                bg_data_root=args.out_root,
                feature_mode=args.feature_mode,
                layer=args.layer,
                k=args.k,
                window_width=args.window_width,
                window_stride=args.window_stride,
                episode_norm=args.episode_norm,
                n_neighbors=args.n_neighbors,
                sticky_lambda=args.sticky_lambda,
            )


if __name__ == "__main__":
    main()
