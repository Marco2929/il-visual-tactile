#!/usr/bin/env python3
"""Host Supervisor & API Server for the ManiFlow Stage 3 & 4 Workbench.

Runs on the Ubuntu host on http://127.0.0.1:8790 (localhost only + session token):
  - Serves the built React/TSX UI (`ui/deploy/web/dist`)
  - Manages the persistent ROS 2 bridge (`workbench_ros_bridge.py`) inside `ros2_dev`
  - Starts/stops allowlisted Stage 3/4 processes inside `ros2_dev`:
      * Policy (`deploy.py`, `deploy_relative.py`, or `mock_progress_deploy.py`)
      * Rollout Logger (`data/rollouts/tools/log_rollout.py`)
  - Proxies sub-10 ms Rollout Gate Start / Fast-Stop & live cameras/telemetry/EE-pose
  - Scans `checkpoints.yaml` + `data/training/models/` + `data/rollouts/runs/`
  - Saves post-run annotations (`outcome.json`) and rebuilds `results.jsonl`,
    `index.csv`, and `REPORT.md` via `annotate_rollouts.py`
"""

import argparse
import ast
import collections
import datetime
import http.server
import io
import json
import math
import mimetypes
import os
import pathlib
import re
import secrets
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from mdns_publisher import AvahiAliasPublisher  # noqa: E402
REPO_ROOT = THIS_DIR.parents[1]
WEB_DIST = THIS_DIR / "web" / "dist"
CHECKPOINTS_YAML = THIS_DIR / "checkpoints.yaml"

MODELS_ROOT = REPO_ROOT / "data" / "training" / "models"
ARCHIVED_MODELS_JSON = MODELS_ROOT / ".archived_models.json"
ROLLOUT_TOOLS_DIR = REPO_ROOT / "data" / "rollouts" / "tools"
ROLLOUTS_RUNS_ROOT = REPO_ROOT / "data" / "rollouts" / "runs"

BG_REPO_DIR = REPO_ROOT / "third_party" / "behavior_graphs"
BG_VENV_PYTHON = BG_REPO_DIR / ".venv" / "bin" / "python"
BG_DATA_ROOT = REPO_ROOT / "data" / "rollouts" / "behavior_graphs"
BG_EXPORT_SCRIPT = ROLLOUT_TOOLS_DIR / "export_behavior_graph.py"
BG_LAUNCHER = REPO_ROOT / "scripts" / "behavior_graphs.sh"
BG_VIEWER_PORT = int(os.environ.get("BEHAVIOR_GRAPHS_PORT", "8793"))

if str(ROLLOUT_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(ROLLOUT_TOOLS_DIR))
import annotate_rollouts as ar  # noqa: E402

RECORD_UTILS_DIR = REPO_ROOT / "data" / "recording" / "record_utils"
RECORDING_DIR = REPO_ROOT / "data" / "recording"
if str(RECORD_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(RECORD_UTILS_DIR))
import episode_labels as el  # noqa: E402
import episode_store as es  # noqa: E402

MOCK_RECORD_SCRIPT = REPO_ROOT / "ui" / "record" / "mock_record.py"
MOCK_DAGGER_SCRIPT = THIS_DIR / "mock_dagger.py"
MOCK_DAGGER_CMD_FILE = RECORDING_DIR / ".mock_dagger_cmd"
MOCK_VIVE_FILE = RECORDING_DIR / ".mock_vive_trigger"
MOCK_LIVE_FRONT = RECORDING_DIR / ".mock_live_front.jpg"
MOCK_LIVE_WRIST = RECORDING_DIR / ".mock_live_wrist.jpg"
MOCK_DAGGER_TELEMETRY = RECORDING_DIR / ".mock_dagger_telemetry.json"

SYS_SRC_IL = REPO_ROOT / "src" / "il_main" / "il_main"
if str(SYS_SRC_IL) not in sys.path:
    sys.path.insert(0, str(SYS_SRC_IL))
try:
    from rollout_positions import POSITIONEN
except Exception:
    POSITIONEN = {
        "P1": "Mitte",
        "P2": "vorne links",
        "P3": "vorne rechts",
        "P4": "hinten links",
        "P5": "hinten rechts",
    }

VALID_HEIGHTS = ("unten", "mitte", "oben")
CONTAINER_NAME = os.environ.get("WORKBENCH_CONTAINER", "ros2_dev")
CONTAINER_WS = "/ros2_ws"

_CKPT_MSE_RE = re.compile(r"val_(?:action_mse|loss)=([0-9]+\.[0-9]+)")
_EPOCH_RE = re.compile(r"epoch=([0-9]+)")


def to_container_path(p: str) -> str:
    raw = str(p).strip()
    host_prefix = str(REPO_ROOT)
    if raw.startswith(host_prefix):
        return CONTAINER_WS + raw[len(host_prefix):]
    return raw


def to_host_path(p: str) -> pathlib.Path:
    raw = str(p).strip()
    if raw.startswith(CONTAINER_WS + "/"):
        return REPO_ROOT / raw[len(CONTAINER_WS) + 1:]
    if raw == CONTAINER_WS:
        return REPO_ROOT
    pp = pathlib.Path(raw)
    return pp if pp.is_absolute() else (REPO_ROOT / pp)


def is_safe_model_path(path: pathlib.Path) -> bool:
    try:
        res = path.resolve()
    except Exception:
        return False
    allowed_roots = [
        (REPO_ROOT / "data" / "training" / "models").resolve(),
        (REPO_ROOT / "data" / "outputs").resolve(),
        (REPO_ROOT / "data" / "training" / "outputs").resolve(),
    ]
    return any(res == root or root in res.parents for root in allowed_roots)


def _extract_ckpt_meta(stem: str) -> Dict[str, Any]:
    ep_m = _EPOCH_RE.search(stem)
    mse_m = _CKPT_MSE_RE.search(stem)
    return {
        "stem": stem,
        "epoch": int(ep_m.group(1)) if ep_m else None,
        "metric": float(mse_m.group(1)) if mse_m else None,
    }


_RUN_ID_RE = re.compile(r"(?:^|[-_])(\d{4})(?:_|$)")


def _build_run_identity(
    run_host: pathlib.Path,
    cfg_doc: Dict[str, Any],
    eval_doc: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Automatically derive crisp, collision-free display names & tags from config + eval metadata."""
    name = run_host.name
    pol = (cfg_doc.get("policy") or {}) if isinstance(cfg_doc, dict) else {}
    task = (cfg_doc.get("task") or {}) if isinstance(cfg_doc, dict) else {}
    ds = (task.get("dataset") or {}) if isinstance(task, dict) else {}
    zarr_p = str((eval_doc or {}).get("zarr_path") or ds.get("zarr_path") or "")
    zname = pathlib.Path(zarr_p).stem if zarr_p else ""
    zl = zname.lower()
    nl = name.lower()

    target = str(ds.get("_target_") or "")
    action_shape = ((task.get("shape_meta") or {}).get("action") or {}).get("shape") or [15]
    is_rel = bool(
        (eval_doc or {}).get("is_relative")
        if (eval_doc and eval_doc.get("is_relative") is not None)
        else (("relative" in target.lower()) or (int(action_shape[0]) == 17) or ("_rel_" in nl) or ("relative" in str(task.get("name") or "").lower()))
    )

    # Action target type (eval_summary takes priority, otherwise inferred from zarr/folder)
    raw_at = (eval_doc or {}).get("action_type")
    if raw_at:
        action_type = str(raw_at)
    elif "inv_ctrl" in zl or "inv_ctrl" in nl:
        action_type = "inverse_controller"
    elif "recorded" in zl or "recorded" in nl:
        action_type = "recorded"
    else:
        action_type = "next_state"

    act_label = (
        "inv_ctrl" if action_type == "inverse_controller"
        else "recorded" if action_type in ("recorded", "recorded_action")
        else "state+1" if action_type == "next_state"
        else action_type
    )
    act_short = (
        "inv" if action_type == "inverse_controller"
        else "rec" if action_type in ("recorded", "recorded_action")
        else "s+1" if action_type == "next_state"
        else action_type[:6]
    )

    # Modalities from config
    rgb_keys = pol.get("rgb_keys") or []
    use_wrist = bool(ds.get("use_wrist_rgb", False)) or ("wrist_rgb" in rgb_keys) or bool(pol.get("wrist_conditioned", False))
    use_front = bool(ds.get("use_front_rgb", False)) or ("front_rgb" in rgb_keys)
    use_pc = bool(pol.get("pc_conditioned", True))
    h_mode = str(ds.get("height_mode") or "").lower()
    mods: List[str] = []
    if use_wrist:
        mods.append("Wrist")
    if use_front:
        mods.append("Front")
    if use_pc:
        mods.append("PC")
    if h_mode == "delta":
        mods.append("ΔZ")
    elif h_mode in ("abs", "absolute"):
        mods.append("AbsZ")
    mod_str = "+".join(mods) if mods else "State"

    # Architecture modifiers (only when non-default)
    to_val = int(cfg_doc.get("n_obs_steps") or ds.get("n_obs_steps") or 2)
    state_hist = bool(pol.get("state_history", False))
    extras: List[str] = []
    if to_val != 2:
        extras.append(f"To{to_val}")
    if state_hist:
        extras.append("Hist")

    # Dataset tag (only surfaced in display name when not the standard box dataset)
    if "tesollo" in zl:
        dataset_tag = "tesollo"
        extras.append("tesollo")
    elif "dagger" in zl:
        dataset_tag = "dagger"
        extras.append("dagger")
    elif "box" in zl:
        dataset_tag = "box"
    else:
        dataset_tag = zname or ""

    m_id = _RUN_ID_RE.search(name)
    rid = f"#{m_id.group(1)}" if m_id else name[:16]
    frame_str = "REL" if is_rel else "ABS"

    display_name = f"{rid} · {frame_str} {mod_str} · {act_label}"
    if extras:
        display_name += " · " + " · ".join(extras)

    # Compact label for scatter plots (collision-free)
    short_parts = [rid, frame_str, act_short]
    if dataset_tag in ("tesollo", "dagger"):
        short_parts.append(dataset_tag[:3])
    elif to_val != 2:
        short_parts.append(f"To{to_val}")
    short_label = " ".join(short_parts)

    return {
        "display_name": display_name,
        "short_label": short_label,
        "is_rel": is_rel,
        "action_type": action_type,
        "modalities": mod_str,
        "dataset_tag": dataset_tag,
    }


def scan_models_catalog() -> Dict[str, Any]:
    """Load curated YAML presets + auto-discover all policy runs & progress heads."""
    curated: List[Dict[str, Any]] = []
    defaults: Dict[str, Any] = {"rollout_root": "data/rollouts/runs", "progress_head": "prg_0008_mt_sqrt_inv"}
    if CHECKPOINTS_YAML.is_file():
        try:
            doc = yaml.safe_load(CHECKPOINTS_YAML.read_text()) or {}
            defaults.update(doc.get("defaults") or {})
            for entry in doc.get("checkpoints") or []:
                run_dir_c = to_container_path(entry.get("run_dir", ""))
                ckpt_file = str(entry.get("ckpt_file", ""))
                run_host = to_host_path(run_dir_c)
                ckpt_exists = (run_host / "checkpoints" / f"{ckpt_file}.ckpt").is_file()
                curated.append({
                    "id": str(entry.get("id") or f"{run_host.name}:{ckpt_file}"),
                    "name": str(entry.get("name") or run_host.name),
                    "mode": str(entry.get("mode") or "deploy_relative"),
                    "run_dir": run_dir_c,
                    "ckpt_file": ckpt_file,
                    "default_label": str(entry.get("default_label") or run_host.name),
                    "inference_steps": int(entry.get("inference_steps", 10)),
                    "use_progress": bool(entry.get("use_progress", True)),
                    "progress_head": str(entry.get("progress_head") or defaults.get("progress_head", "")),
                    "description": str(entry.get("description") or ""),
                    "exists": ckpt_exists,
                })
        except Exception as e:
            print(f"[Workbench] WARN: Could not parse {CHECKPOINTS_YAML}: {e}", flush=True)

    # Auto-discover all runs having checkpoints/*.ckpt (baselines, ablation, and top-level runs)
    discovered_runs: List[Dict[str, Any]] = []
    seen_run_dirs: set = set()
    scan_roots: List[Tuple[str, pathlib.Path, bool]] = [
        ("clearml", MODELS_ROOT / "clearml", True),
        ("ablation", MODELS_ROOT / "ablation", True),
        ("models", MODELS_ROOT, False),
        ("baselines", MODELS_ROOT / "baselines", True),
    ]
    for group_name, root, recursive in scan_roots:
        if not root.is_dir():
            continue
        if recursive:
            ckpt_dirs = sorted(root.rglob("checkpoints"))
        else:
            ckpt_dirs = sorted(
                d / "checkpoints"
                for d in root.iterdir()
                if d.is_dir() and d.name not in ("baselines", "ablation", "clearml", "progress_heads") and (d / "checkpoints").is_dir()
            )
        for ckpt_dir in ckpt_dirs:
            if not ckpt_dir.is_dir():
                continue
            run_host = ckpt_dir.parent.resolve()
            if str(run_host) in seen_run_dirs:
                continue
            seen_run_dirs.add(str(run_host))
            ckpts_raw = [p.stem for p in sorted(ckpt_dir.glob("*.ckpt"))]
            if not ckpts_raw:
                continue
            task_name = "?"
            cfg_doc: Dict[str, Any] = {}
            cfg_p = run_host / ".hydra" / "config.yaml"
            if cfg_p.is_file():
                try:
                    cfg_doc = yaml.safe_load(cfg_p.read_text()) or {}
                    task_cfg = cfg_doc.get("task") or {}
                    task_name = str(task_cfg.get("name") or task_cfg.get("task_name") or "?")
                except Exception:
                    pass
            eval_doc: Optional[Dict[str, Any]] = None
            eval_info: Dict[str, Any] = {}
            eval_p = run_host / "eval_summary.json"
            if eval_p.is_file():
                try:
                    ed = json.loads(eval_p.read_text())
                    eval_doc = ed
                    dry = ed.get("dryrun") or {}
                    eval_info = {
                        "best_ckpt": ed.get("best_ckpt"),
                        "best_epoch": ed.get("best_epoch"),
                        "best_val_action_mse": ed.get("best_val_action_mse"),
                        "best_pos_mae_mm": ed.get("best_pos_mae_mm"),
                        "best_z_mae_mm": ed.get("best_z_mae_mm"),
                        "best_hand_mae_deg": ed.get("best_hand_mae_deg"),
                        "action_type": ed.get("action_type"),
                        "is_relative": ed.get("is_relative"),
                        "gate": ed.get("gate"),
                        "dryrun_closed": dry.get("closed_loop"),
                        "dryrun_open": dry.get("open_loop"),
                        "latency": ed.get("latency"),
                        "has_traces": (run_host / "eval_traces.json").is_file(),
                        "evaluated_at": ed.get("evaluated_at") or ed.get("timestamp"),
                    }
                except Exception:
                    pass
            ident = _build_run_identity(run_host, cfg_doc, eval_doc)
            is_rel = ident["is_rel"]
            ckpt_items = sorted(
                [_extract_ckpt_meta(s) for s in ckpts_raw],
                key=lambda x: (x["metric"] if x["metric"] is not None else 9999.0, -(x["epoch"] or -1), x["stem"]),
            )
            discovered_runs.append({
                "group": group_name,
                "run_name": run_host.name,
                "display_name": ident["display_name"],
                "short_label": ident["short_label"],
                "action_type": ident["action_type"],
                "modalities": ident["modalities"],
                "dataset_tag": ident["dataset_tag"],
                "run_dir": to_container_path(str(run_host)),
                "task_name": task_name,
                "suggested_mode": "deploy_relative" if is_rel else "deploy",
                "checkpoints": ckpt_items,
                "eval": eval_info,
            })

    # Auto-generate Deploy presets for every non-archived evaluated run not already pinned in checkpoints.yaml
    pinned_run_dirs = {c["run_dir"] for c in curated}
    archived_set = _load_archived_models()
    auto_presets: List[Tuple[int, str, Dict[str, Any]]] = []
    _gate_rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    for r in discovered_runs:
        r_dir = r["run_dir"]
        if r_dir in pinned_run_dirs or r_dir in archived_set:
            continue
        ev = r.get("eval") or {}
        best_ckpt_raw = ev.get("best_ckpt")
        if best_ckpt_raw:
            ckpt_stem = pathlib.Path(str(best_ckpt_raw)).stem
        elif r["group"] == "clearml" and r["checkpoints"]:
            ckpt_stem = r["checkpoints"][0]["stem"]
        else:
            continue
        run_host = to_host_path(r_dir)
        if not (run_host / "checkpoints" / f"{ckpt_stem}.ckpt").is_file():
            if r["checkpoints"]:
                ckpt_stem = r["checkpoints"][0]["stem"]
            else:
                continue
        gate_st = str((ev.get("gate") or {}).get("status") or "EVAL")
        best_ep = ev.get("best_epoch")
        ep_tag = f" (Ep {best_ep})" if best_ep is not None else ""
        src_tag = "ClearML" if r["group"] == "clearml" else "Auto"
        desc_parts: List[str] = [f"Input: {r['modalities']}"]
        if ev.get("best_pos_mae_mm") is not None:
            desc_parts.append(f"Pos {float(ev['best_pos_mae_mm']):.1f} mm")
        if ev.get("best_z_mae_mm") is not None:
            desc_parts.append(f"Z {float(ev['best_z_mae_mm']):.1f} mm")
        cl = ev.get("dryrun_closed") or {}
        if cl.get("z_min_err_p50_mm") is not None and cl.get("z_min_err_min_mm") is not None:
            desc_parts.append(
                f"Z_CL {float(cl['z_min_err_p50_mm']):+.1f}/{float(cl['z_min_err_min_mm']):+.1f} mm"
            )
        lat = ev.get("latency") or {}
        if lat.get("infer_p50_ms") is not None:
            desc_parts.append(f"{float(lat['infer_p50_ms']):.0f} ms")
        reasons = (ev.get("gate") or {}).get("reasons") or []
        if reasons and gate_st != "PASS":
            desc_parts.append(str(reasons[0]))
        clean_label = re.sub(r"[^a-zA-Z0-9_.-]+", "_", r["run_name"])[:48]
        if best_ep is not None:
            clean_label = f"{clean_label}_e{best_ep}"
        preset = {
            "id": f"auto:{r['run_name']}:{ckpt_stem}",
            "name": f"[{src_tag} · {gate_st}] {r['display_name']}{ep_tag}",
            "mode": r["suggested_mode"],
            "run_dir": r_dir,
            "ckpt_file": ckpt_stem,
            "default_label": clean_label,
            "inference_steps": 10,
            "use_progress": True,
            "progress_head": str(defaults.get("progress_head", "prg_0008_mt_sqrt_inv")),
            "description": " | ".join(desc_parts),
            "exists": True,
            "auto": True,
        }
        eval_ts = str(ev.get("evaluated_at") or "")
        auto_presets.append((_gate_rank.get(gate_st, 3), eval_ts, preset))

    auto_presets.sort(key=lambda t: t[1], reverse=True)
    auto_presets.sort(key=lambda t: t[0])

    pinned_active = [c for c in curated if c["name"].startswith("[Aktiv")]
    pinned_other = [c for c in curated if not c["name"].startswith("[Aktiv")]
    curated = pinned_active + [t[2] for t in auto_presets] + pinned_other

    # Progress Heads
    progress_heads: List[Dict[str, Any]] = []
    ph_root = MODELS_ROOT / "progress_heads"
    if ph_root.is_dir():
        for d in sorted(ph_root.iterdir()):
            if not d.is_dir():
                continue
            pt = d / "best_progress_head.pt"
            if not pt.is_file():
                pts = sorted(d.glob("*.pt"))
                pt = pts[0] if pts else pt
            if pt.is_file():
                progress_heads.append({
                    "name": d.name,
                    "path": to_container_path(str(pt)),
                    "is_recommended": d.name in ("prg_0008_mt_sqrt_inv", "prg_0011_cls_sqrt_inv"),
                })

    return {
        "defaults": defaults,
        "curated": curated,
        "runs": discovered_runs,
        "progress_heads": progress_heads,
    }


class ManagedDockerProcess:
    """Manages one allowlisted process inside `ros2_dev` with live log streaming + clean SIGINT."""

    def __init__(self, slot: str, max_lines: int = 800):
        self.slot = slot
        self.pid_file = f"/tmp/wb_{slot}_{os.getuid()}.pid"
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.reader_thread: Optional[threading.Thread] = None
        self.logs: collections.deque = collections.deque(maxlen=max_lines)
        self.seq: int = 0
        self.started_at: Optional[float] = None
        self.meta: Dict[str, Any] = {}
        self.exit_code: Optional[int] = None

    def _reap_pidfile(self):
        try:
            subprocess.run(
                [
                    "docker", "exec", CONTAINER_NAME, "bash", "-c",
                    (
                        f"if [ -f {self.pid_file} ]; then "
                        f"P=$(cat {self.pid_file} 2>/dev/null || true); "
                        f"if [ -n \"$P\" ] && kill -0 \"$P\" 2>/dev/null; then "
                        f"kill -INT \"$P\" 2>/dev/null || true; sleep 0.4; "
                        f"kill -TERM \"$P\" 2>/dev/null || true; "
                        f"fi; rm -f {self.pid_file}; fi"
                    ),
                ],
                timeout=3.0,
                check=False,
                capture_output=True,
            )
        except Exception:
            pass

    def _append_log(self, line: str):
        with self.lock:
            self.seq += 1
            self.logs.append({"id": self.seq, "t": round(time.time(), 2), "line": line.rstrip("\r\n")})

    def is_running(self) -> bool:
        with self.lock:
            if self.proc is None:
                return False
            rc = self.proc.poll()
            if rc is not None:
                self.exit_code = rc
                return False
            return True

    def start(self, bash_cmd: str, meta: Optional[Dict[str, Any]] = None, as_host_user: bool = False, host_cmd: Optional[List[str]] = None) -> Dict[str, Any]:
        if self.is_running():
            self.stop()
        if host_cmd is None:
            self._reap_pidfile()

        self.is_host = host_cmd is not None
        if host_cmd is not None:
            cmd = list(host_cmd)
        else:
            wrapped = (
                f"source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; "
                f"[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash >/dev/null 2>&1; "
                f"cd /ros2_ws; "
                f"echo $$ > {self.pid_file}; "
                f"{bash_cmd}"
            )
            cmd = ["docker", "exec", "-i"]
            if as_host_user:
                cmd += ["-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
            cmd += [CONTAINER_NAME, "bash", "-c", wrapped]

        with self.lock:
            self.logs.clear()
            self.exit_code = None
            self.started_at = time.time()
            self.meta = dict(meta or {})

        self._append_log(f"[Workbench] Starting `{self.slot}`...")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        with self.lock:
            self.proc = proc

        def _pump():
            try:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    # Collapse \r status bars into clean last update
                    clean = raw.split("\r")[-1] if "\r" in raw else raw
                    if clean.strip():
                        self._append_log(clean)
            except Exception as e:
                self._append_log(f"[Workbench] Log stream ended: {e}")
            finally:
                rc = proc.wait()
                with self.lock:
                    self.exit_code = rc
                self._append_log(f"[Workbench] `{self.slot}` exited (rc={rc}).")

        th = threading.Thread(target=_pump, daemon=True)
        th.start()
        with self.lock:
            self.reader_thread = th
        return self.status()

    def stop(self, timeout_s: float = 4.5) -> Dict[str, Any]:
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return self.status()

        self._append_log(f"[Workbench] Sending SIGINT to `{self.slot}`...")
        if getattr(self, "is_host", False):
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                pass
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
            return self.status()
        try:
            subprocess.run(
                ["docker", "exec", CONTAINER_NAME, "bash", "-c", f"if [ -f {self.pid_file} ]; then kill -INT $(cat {self.pid_file}) 2>/dev/null || true; fi"],
                timeout=2.0,
                check=False,
                capture_output=True,
            )
        except Exception:
            pass

        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self._append_log(f"[Workbench] SIGTERM fallback for `{self.slot}`...")
            try:
                subprocess.run(
                    ["docker", "exec", CONTAINER_NAME, "bash", "-c", f"if [ -f {self.pid_file} ]; then kill -TERM $(cat {self.pid_file}) 2>/dev/null || true; fi"],
                    timeout=2.0,
                    check=False,
                    capture_output=True,
                )
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
        self._reap_pidfile()
        return self.status()

    def status(self) -> Dict[str, Any]:
        running = self.is_running()
        with self.lock:
            return {
                "slot": self.slot,
                "running": running,
                "exit_code": self.exit_code,
                "started_at": self.started_at,
                "uptime_s": round(time.time() - self.started_at, 1) if (running and self.started_at) else None,
                "meta": dict(self.meta),
                "log_seq": self.seq,
            }

    def logs_since(self, since: int = 0) -> Dict[str, Any]:
        with self.lock:
            items = [x for x in self.logs if x["id"] > since]
            return {"slot": self.slot, "seq": self.seq, "lines": items}

    def has_log_matching(self, needle: str) -> bool:
        with self.lock:
            return any(needle in x["line"] for x in self.logs)


class BridgeClient:
    """Fast HTTP client talking to the persistent ROS 2 bridge on localhost:8791."""

    def __init__(self, port: int = 8791):
        self.base = f"http://127.0.0.1:{port}"

    def get_json(self, path: str, timeout: float = 0.6) -> Optional[Dict[str, Any]]:
        try:
            req = urllib.request.Request(self.base + path, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def get_bytes(self, path: str, timeout: float = 0.6) -> Optional[bytes]:
        try:
            req = urllib.request.Request(self.base + path, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            return None

    def post_json(self, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 0.8) -> Tuple[bool, Dict[str, Any]]:
        try:
            raw = json.dumps(payload or {}).encode("utf-8")
            req = urllib.request.Request(
                self.base + path,
                data=raw,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return True, json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return False, {"ok": False, "error": str(e)}


def _read_jsonl_list(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except Exception:
        pass
    return out


def _decimate_idx(n: int, max_pts: int = 180) -> List[int]:
    if n <= max_pts:
        return list(range(n))
    step = (n - 1) / float(max_pts - 1)
    return [int(round(i * step)) for i in range(max_pts)]


def list_rollout_groups() -> List[Dict[str, Any]]:
    if not ROLLOUTS_RUNS_ROOT.is_dir():
        return []
    groups = []
    for d in sorted(ROLLOUTS_RUNS_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        rdirs = ar.rollout_dirs(d)
        complete = 0
        counts = {v: 0 for v in ar.VERDICTS}
        unlabelled = 0
        for rd in rdirs:
            if not ar.is_complete(rd):
                continue
            complete += 1
            oc = ar.read_json(rd / "outcome.json", {})
            v = oc.get("verdict")
            if v in counts:
                counts[v] += 1
            else:
                unlabelled += 1
        scored = counts["success"] + counts["partial"] + counts["fail"]
        rate = round((counts["success"] / scored) * 100.0, 1) if scored > 0 else None
        groups.append({
            "name": d.name,
            "total": len(rdirs),
            "complete": complete,
            "unlabelled": unlabelled,
            "scored": scored,
            "counts": counts,
            "success_rate": rate,
            "mtime": d.stat().st_mtime,
        })
    return groups


def list_rollouts_in_group(group: str) -> Dict[str, Any]:
    gdir = (ROLLOUTS_RUNS_ROOT / group).resolve()
    if not gdir.is_dir() or ROLLOUTS_RUNS_ROOT.resolve() not in gdir.parents:
        return {"ok": False, "error": f"Unknown rollout group: {group}"}
    items = []
    counts = {v: 0 for v in ar.VERDICTS}
    unlabelled = 0
    for rd in ar.rollout_dirs(gdir):
        comp = ar.is_complete(rd)
        meta = ar.read_json(rd / "meta.json", {})
        summary = ar.read_json(rd / "summary.json", {})
        outcome = ar.read_json(rd / "outcome.json", None)
        merged = {**ar.blank_outcome(rd, group), **(outcome or {})}
        verdict = merged.get("verdict")
        if comp:
            if verdict in counts:
                counts[verdict] += 1
            else:
                unlabelled += 1
        items.append({
            "name": rd.name,
            "index": ar.rollout_index(rd),
            "complete": comp,
            "has_wrist_bag": (rd / "wrist_bag").is_dir(),
            "outcome": merged,
            "meta": {
                "checkpoint": meta.get("checkpoint"),
                "notes": meta.get("notes", ""),
                "started_wall": meta.get("started_wall"),
                "git_commit": meta.get("git_commit"),
                "num_inference_steps": meta.get("num_inference_steps"),
            },
            "summary": summary,
        })
    scored = counts["success"] + counts["partial"] + counts["fail"]
    return {
        "ok": True,
        "group": group,
        "counts": counts,
        "unlabelled": unlabelled,
        "scored": scored,
        "success_rate": round((counts["success"] / scored) * 100.0, 1) if scored > 0 else None,
        "rollouts": list(reversed(items)),  # newest rollout first
    }


def _read_npy_from_bytes(raw: bytes) -> Tuple[Tuple[int, ...], List[float]]:
    """Pure-Python NPY reader for float32/float64 1D/2D arrays (no host numpy required)."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("Invalid NPY magic")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        hdr_start = 10
    else:
        hlen = struct.unpack("<I", raw[8:12])[0]
        hdr_start = 12
    hdr = ast.literal_eval(raw[hdr_start:hdr_start + hlen].decode("latin1").strip())
    descr = hdr["descr"]
    shape = tuple(hdr["shape"])
    data_bytes = raw[hdr_start + hlen:]
    fmt_map = {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i", "|b1": "?"}
    if descr not in fmt_map:
        raise ValueError(f"Unsupported NPY dtype {descr}")
    count = 1
    for s in shape:
        count *= s
    vals = list(struct.unpack("<" + fmt_map[descr] * count, data_bytes[:count * struct.calcsize("<" + fmt_map[descr])]))
    return shape, vals


def _read_npz_arrays(npz_path: pathlib.Path, want_keys: Tuple[str, ...]) -> Dict[str, Tuple[Tuple[int, ...], List[float]]]:
    out: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    with zipfile.ZipFile(npz_path, "r") as zf:
        names = set(zf.namelist())
        for k in want_keys:
            fn = f"{k}.npy"
            if fn in names:
                try:
                    out[k] = _read_npy_from_bytes(zf.read(fn))
                except Exception:
                    pass
    return out


def get_rollout_detail(group: str, rollout_name: str) -> Dict[str, Any]:
    rdir = (ROLLOUTS_RUNS_ROOT / group / rollout_name).resolve()
    base = ROLLOUTS_RUNS_ROOT.resolve()
    if not rdir.is_dir() or base not in rdir.parents:
        return {"ok": False, "error": f"Unknown rollout: {group}/{rollout_name}"}

    meta = ar.read_json(rdir / "meta.json", {})
    summary = ar.read_json(rdir / "summary.json", {})
    raw_outcome = ar.read_json(rdir / "outcome.json", {})
    outcome = {**ar.blank_outcome(rdir, group), **raw_outcome}

    target_rows = _read_jsonl_list(rdir / "target_frame.jsonl")
    buf_rows = _read_jsonl_list(rdir / "buffer_status.jsonl")
    evt_rows = _read_jsonl_list(rdir / "events.jsonl")
    js_rows = _read_jsonl_list(rdir / "joint_states.jsonl")

    target_series = []
    if target_rows:
        for idx in _decimate_idx(len(target_rows), 160):
            r = target_rows[idx]
            p = r.get("pose") or []
            if len(p) >= 3:
                target_series.append({
                    "t": round(float(r.get("t", 0.0)), 2),
                    "x": round(float(p[0]), 4),
                    "y": round(float(p[1]), 4),
                    "z": round(float(p[2]), 4),
                })

    closure_series = []
    if js_rows:
        # Index finger joints rj_dg_2_1..2_4 sit at indices 10..13 of JOINT_NAMES (6 arm + 4 thumb + 4 index)
        for idx in _decimate_idx(len(js_rows), 160):
            r = js_rows[idx]
            pos = r.get("positions") or []
            if len(pos) >= 14:
                close_deg = sum(math.degrees(float(v)) for v in pos[10:14])
                closure_series.append({
                    "t": round(float(r.get("t", 0.0)), 2),
                    "deg": round(close_deg, 1),
                })

    buf_series = []
    if buf_rows:
        for idx in _decimate_idx(len(buf_rows), 160):
            r = buf_rows[idx]
            buf_series.append({
                "t": round(float(r.get("t", 0.0)), 2),
                "depth": int(r.get("depth", 0)),
            })

    prog_events = [r for r in evt_rows if r.get("type") == "progress"]
    prog_series = []
    if prog_events:
        for idx in _decimate_idx(len(prog_events), 160):
            r = prog_events[idx]
            prog_series.append({
                "t": round(float(r.get("t", 0.0)), 2),
                "progress": round(float(r.get("value", 0.0)), 4),
            })

    if (rdir / "progress.npz").is_file():
        try:
            pz = _read_npz_arrays(rdir / "progress.npz", ("t", "progress"))
            if "t" in pz and "progress" in pz and len(pz["progress"][1]) > 0:
                raw_t = pz["t"][1]
                pvals = pz["progress"][1]
                dur_s = float(summary.get("duration_s") or 1.0)
                if len(raw_t) > 1 and raw_t[-1] > dur_s * 2.5:
                    n = len(raw_t)
                    raw_t = [i * (dur_s / (n - 1)) for i in range(n)]
                prog_series = [
                    {"t": round(float(raw_t[i]), 2), "progress": round(float(pvals[i]), 4)}
                    for i in _decimate_idx(len(pvals), 160)
                ]
        except Exception:
            pass

    status_events = [
        {"t": round(float(r.get("t", 0.0)), 2), "value": str(r.get("value", ""))}
        for r in evt_rows
        if r.get("type") == "status"
    ][:30]

    return {
        "ok": True,
        "group": group,
        "rollout": rollout_name,
        "complete": ar.is_complete(rdir),
        "has_wrist_bag": (rdir / "wrist_bag").is_dir(),
        "has_npz": (rdir / "rollout.npz").is_file(),
        "meta": meta,
        "summary": summary,
        "outcome": outcome,
        "series": {
            "target_pose": target_series,
            "closure": closure_series,
            "buffer": buf_series,
            "progress": prog_series,
            "status_events": status_events,
        },
    }


def pin_checkpoint_preset(body: Dict[str, Any]) -> Dict[str, Any]:
    """Append or update a curated checkpoint entry inside ui/deploy/checkpoints.yaml."""
    run_dir = to_container_path(str(body.get("run_dir") or ""))
    ckpt_file = str(body.get("ckpt_file") or "").strip()
    mode = str(body.get("mode") or "deploy_relative").strip()
    name = str(body.get("name") or f"{pathlib.Path(run_dir).name} ({ckpt_file})").strip()
    desc = str(body.get("description") or "").strip()
    label = str(body.get("default_label") or pathlib.Path(run_dir).name).strip()
    ph = str(body.get("progress_head") or "prg_0008_mt_sqrt_inv").strip()
    steps = int(body.get("inference_steps", 10))
    use_prog = bool(body.get("use_progress", True))

    if mode not in ("deploy", "deploy_relative") or not run_dir or not ckpt_file:
        return {"ok": False, "error": "Invalid preset fields"}
    ckpt_host = to_host_path(run_dir) / "checkpoints" / f"{ckpt_file}.ckpt"
    if not is_safe_model_path(ckpt_host) or not ckpt_host.is_file():
        return {"ok": False, "error": f"Checkpoint not found: {ckpt_host}"}

    doc = yaml.safe_load(CHECKPOINTS_YAML.read_text()) if CHECKPOINTS_YAML.is_file() else {}
    doc = doc or {}
    ckpts = list(doc.get("checkpoints") or [])
    preset_id = re.sub(r"[^a-zA-Z0-9_]+", "_", f"{pathlib.Path(run_dir).name[:24]}_{ckpt_file[:16]}").strip("_")
    new_entry = {
        "id": preset_id,
        "name": name,
        "mode": mode,
        "run_dir": run_dir,
        "ckpt_file": ckpt_file,
        "default_label": label,
        "inference_steps": steps,
        "use_progress": use_prog,
        "progress_head": ph,
        "description": desc,
    }
    replaced = False
    for i, item in enumerate(ckpts):
        if to_container_path(str(item.get("run_dir", ""))) == run_dir and str(item.get("ckpt_file", "")) == ckpt_file:
            ckpts[i] = new_entry
            replaced = True
            break
    if not replaced:
        ckpts.insert(0, new_entry)
    doc["checkpoints"] = ckpts
    tmp = CHECKPOINTS_YAML.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    os.replace(tmp, CHECKPOINTS_YAML)
    return {"ok": True, "catalog": scan_models_catalog()}


def save_rollout_label(group: str, rollout_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    gdir = (ROLLOUTS_RUNS_ROOT / group).resolve()
    rdir = (gdir / rollout_name).resolve()
    base = ROLLOUTS_RUNS_ROOT.resolve()
    if not rdir.is_dir() or base not in rdir.parents:
        return {"ok": False, "error": f"Unknown rollout: {group}/{rollout_name}"}

    verdict = payload.get("verdict")
    if verdict not in ar.VERDICTS:
        return {"ok": False, "error": f"Invalid verdict: {verdict}"}

    failure_mode = payload.get("failure_mode")
    if verdict == "success" and not failure_mode:
        failure_mode = "none"

    oc_path = rdir / "outcome.json"
    existing = ar.read_json(oc_path, {})
    merged = {
        **ar.blank_outcome(rdir, group),
        **{k: v for k, v in existing.items() if v not in (None, "")},
    }
    merged["verdict"] = verdict
    merged["success"] = ar.SUCCESS_OF[verdict]
    merged["failure_mode"] = failure_mode or ("none" if verdict == "success" else "other")
    merged["comment"] = str(payload.get("comment") or "").strip()

    tags_in = payload.get("tags")
    if isinstance(tags_in, list):
        merged["tags"] = [str(t).strip() for t in tags_in if str(t).strip()]
    elif isinstance(tags_in, str):
        merged["tags"] = [t.strip() for t in tags_in.split(",") if t.strip()]

    beh_in = payload.get("behavior") or {}
    beh = dict(merged.get("behavior") or {})
    for k in ar.BEHAVIOR_KEYS:
        val = beh_in.get(k)
        beh[k] = int(val) if val in (0, 1, 2, "0", "1", "2") else None
    merged["behavior"] = beh
    merged["annotator"] = str(payload.get("annotator") or os.environ.get("USER", "workbench")).strip() or "workbench"
    merged["annotated_wall"] = datetime.datetime.now().isoformat()

    try:
        tmp = oc_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, indent=2))
        os.replace(tmp, oc_path)
        ar.rebuild(gdir, group)
    except PermissionError:
        # Fallback for legacy rollouts created by root inside ros2_dev
        r_idx = ar.rollout_index(rdir)
        cmd = [
            "docker", "exec", CONTAINER_NAME, "/usr/bin/python3",
            "/ros2_ws/data/rollouts/tools/annotate_rollouts.py",
            "--ckpt", group,
            "--only", str(r_idx if r_idx is not None else rollout_name.replace("rollout_", "")),
            "--verdict", verdict,
            "--failure-mode", str(merged["failure_mode"]),
            "--comment", str(merged["comment"]),
            "--annotator", str(merged["annotator"]),
        ]
        if merged["tags"]:
            cmd += ["--tags", ",".join(merged["tags"])]
        for k in ar.BEHAVIOR_KEYS:
            if beh.get(k) is not None:
                cmd += [f"--{k}", str(beh[k])]
        subprocess.run(cmd, check=True, timeout=15.0)
    return {"ok": True, "outcome": merged, "group_data": list_rollouts_in_group(group)}


def discard_rollout(group: str, rollout_name: str) -> Dict[str, Any]:
    gdir = (ROLLOUTS_RUNS_ROOT / group).resolve()
    rdir = (gdir / rollout_name).resolve()
    base = ROLLOUTS_RUNS_ROOT.resolve()
    if (
        not rdir.is_dir()
        or base not in rdir.parents
        or rdir.parent != gdir
        or not rollout_name.startswith("rollout_")
    ):
        return {"ok": False, "error": f"Unknown rollout: {group}/{rollout_name}"}

    try:
        shutil.rmtree(rdir)
    except PermissionError:
        c_rdir = f"/ros2_ws/data/rollouts/runs/{group}/{rollout_name}"
        subprocess.run(
            ["docker", "exec", CONTAINER_NAME, "rm", "-rf", c_rdir],
            check=True,
            timeout=15.0,
        )
    except OSError as exc:
        return {"ok": False, "error": f"Failed to discard rollout: {exc}"}

    try:
        ar.rebuild(gdir, group)
    except PermissionError:
        subprocess.run(
            [
                "docker", "exec", CONTAINER_NAME, "/usr/bin/python3",
                "/ros2_ws/data/rollouts/tools/annotate_rollouts.py",
                "--ckpt", group, "--rebuild",
            ],
            check=False,
            timeout=15.0,
        )
    except Exception:
        pass

    return {"ok": True, "discarded": rollout_name, "group_data": list_rollouts_in_group(group)}


def _bg_dinov3_ready() -> bool:
    """Fast check whether torch + timm are available for DINOv3 extraction."""
    lib_dir = BG_REPO_DIR / ".venv" / "lib"
    if lib_dir.is_dir():
        for sp in lib_dir.glob("python*/site-packages"):
            if (sp / "torch").is_dir() and (sp / "timm").is_dir():
                return True
    has_timm_site = (BG_REPO_DIR / ".dinov3_site" / "timm").is_dir()
    lerobot_lib = pathlib.Path.home() / "venvs" / "lerobot" / "lib"
    if lerobot_lib.is_dir():
        for sp in lerobot_lib.glob("python*/site-packages"):
            if (sp / "torch").is_dir() and (has_timm_site or (sp / "timm").is_dir()):
                return True
    return False


def _bg_viewer_http_ready(port: int = BG_VIEWER_PORT) -> bool:
    """Return True only once Streamlit's /_stcore/health actually answers 200 OK."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/_stcore/health", method="GET")
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            return resp.status == 200
    except Exception:
        return False


_BG_BAKED_VISION_LAYERS = frozenset({"dinov3", "dinov3_patch", "dinov3_pooled", "dino_patch", "dino_pooled"})


def scan_behavior_graphs_status(check_viewer_health: bool = False) -> Dict[str, Any]:
    """Summarize exported rollout collections & built Behavior Graph runs."""
    groups_out = []
    total_built_runs = 0
    for g in list_rollout_groups():
        name = g["name"]
        src_dir = ROLLOUTS_RUNS_ROOT / name
        emb_count = 0
        if src_dir.is_dir():
            for rd in src_dir.iterdir():
                if rd.is_dir() and rd.name.startswith("rollout_") and (rd / "embeddings.npz").is_file():
                    emb_count += 1

        exp_dir = BG_DATA_ROOT / "rollouts" / name
        meta_path = exp_dir / "episodes" / "metadata.yaml"
        exported = meta_path.is_file()
        exported_layers: List[str] = []
        exported_videos = 0
        if exported:
            emb_dir = exp_dir / "policy_embeddings"
            if emb_dir.is_dir():
                exported_layers = sorted(p.stem for p in emb_dir.glob("*.npz"))
            media_dir = exp_dir / "media" / "wrist"
            if media_dir.is_dir():
                exported_videos = len(list(media_dir.glob("*.mp4")))

        runs_out = []
        runs_parent = BG_DATA_ROOT / "runs" / name
        if runs_parent.is_dir():
            for run_d in sorted(runs_parent.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if run_d.is_dir() and (run_d / "graph.json").is_file():
                    runs_out.append({
                        "name": run_d.name,
                        "path": str(run_d),
                        "mtime": run_d.stat().st_mtime,
                    })
        total_built_runs += len(runs_out)

        groups_out.append({
            **g,
            "online_embeddings_count": emb_count,
            "exported": exported,
            "exported_layers": exported_layers,
            "exported_videos": exported_videos,
            "built_runs": runs_out,
        })

    return {
        "venv_ready": BG_VENV_PYTHON.is_file(),
        "dinov3_ready": _bg_dinov3_ready(),
        "total_built_runs": total_built_runs,
        "viewer_port": BG_VIEWER_PORT,
        "viewer_url": f"http://127.0.0.1:{BG_VIEWER_PORT}",
        "viewer_ready": _bg_viewer_http_ready() if check_viewer_health else False,
        "data_root": str(BG_DATA_ROOT),
        "groups": groups_out,
    }


_KINEMATICS_CACHE: Dict[str, Tuple[float, Any]] = {}


def _median_opt(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    return float(s[n // 2]) if (n % 2 == 1) else float(0.5 * (s[n // 2 - 1] + s[n // 2]))


def _descent_band_stats(ts: List[float], zs: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Height-banded descent speed (mm/s) & time (s) across middle 70% of Z descent.

    Stop-time independent: uses strictly the crossing from (z0 - 15% drop) down to
    (z_min + 15% drop) prior to the lowest Z point.
    """
    if len(zs) < 8 or len(ts) != len(zs):
        return None, None
    i_min = min(range(len(zs)), key=lambda i: zs[i])
    if i_min < 4:
        return None, None
    z0, zmin = float(zs[0]), float(zs[i_min])
    drop = z0 - zmin
    if drop < 30.0:
        return None, None
    z_hi = z0 - 0.15 * drop
    z_lo = zmin + 0.15 * drop
    i_hi = next((i for i in range(i_min + 1) if zs[i] <= z_hi), None)
    i_lo = next((i for i in range(i_min + 1) if zs[i] <= z_lo), None)
    if i_hi is None or i_lo is None or i_lo <= i_hi:
        return None, None
    dt = float(ts[i_lo] - ts[i_hi])
    if dt <= 0.05:
        return None, None
    vz = (float(zs[i_hi]) - float(zs[i_lo])) / dt
    return round(vz, 1), round(dt, 2)


def _sawtooth_dip_pct(ts: List[float], vs: List[float], chunk_ts: List[float]) -> Optional[float]:
    """Median % speed dip right after chunk boundaries vs. mid-chunk speed on moving segments."""
    if not chunk_ts or len(ts) < 10 or len(ts) != len(vs):
        return None
    dips: List[float] = []
    t_end = float(ts[-1])
    for k, ct in enumerate(chunk_ts):
        ct_next = float(chunk_ts[k + 1]) if (k + 1 < len(chunk_ts)) else t_end
        if ct_next - ct < 0.30:
            continue
        v_seam = [float(vs[i]) for i in range(len(ts)) if ct <= ts[i] <= ct + 0.20]
        v_mid = [float(vs[i]) for i in range(len(ts)) if ct + 0.22 <= ts[i] <= ct_next - 0.05]
        if v_seam and v_mid:
            vm = _median_opt(v_mid)
            if vm is not None and vm > 25.0:
                dips.append((vm - min(v_seam)) / vm * 100.0)
    m = _median_opt(dips)
    return round(m, 1) if m is not None else None


def _compute_trace_kinematics(traces_path: pathlib.Path) -> Dict[str, Dict[str, Optional[float]]]:
    if not traces_path.is_file():
        return {}
    key = f"tr:{traces_path}"
    mtime = traces_path.stat().st_mtime
    cached = _KINEMATICS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    out: Dict[str, Dict[str, Optional[float]]] = {}
    try:
        doc = json.loads(traces_path.read_text(encoding="utf-8"))
        for mode in ("closed_loop", "open_loop"):
            vzs, dts, vzds, dips = [], [], [], []
            for ep in doc.get("episodes") or []:
                tr = ep.get(mode) or {}
                ts = tr.get("t_s") or []
                ze = tr.get("z_exec_mm") or []
                zd = tr.get("z_demo_mm") or []
                ve = tr.get("v_exec_mms") or []
                cts = tr.get("chunk_t_s") or []
                vz_e, dt_e = _descent_band_stats(ts, ze)
                vz_d, _ = _descent_band_stats(ts, zd)
                dip = _sawtooth_dip_pct(ts, ve, cts)
                if vz_e is not None:
                    vzs.append(vz_e)
                if dt_e is not None:
                    dts.append(dt_e)
                if vz_d is not None:
                    vzds.append(vz_d)
                if dip is not None:
                    dips.append(dip)
            vz_m = _median_opt(vzs)
            vzd_m = _median_opt(vzds)
            dt_m = _median_opt(dts)
            dip_m = _median_opt(dips)
            out[mode] = {
                "descent_vz_mms": round(vz_m, 1) if vz_m is not None else None,
                "descent_vz_demo_mms": round(vzd_m, 1) if vzd_m is not None else None,
                "descent_vz_ratio": round(vz_m / vzd_m, 2) if (vz_m is not None and vzd_m and vzd_m > 1.0) else None,
                "descent_time_s": round(dt_m, 2) if dt_m is not None else None,
                "sawtooth_dip_pct": round(dip_m, 1) if dip_m is not None else None,
            }
    except Exception:
        out = {}
    _KINEMATICS_CACHE[key] = (mtime, out)
    return out


def _compute_real_descent_speed(tf_path: pathlib.Path) -> Tuple[Optional[float], Optional[float]]:
    if not tf_path.is_file():
        return None, None
    key = f"rl:{tf_path}"
    mtime = tf_path.stat().st_mtime
    cached = _KINEMATICS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    res: Tuple[Optional[float], Optional[float]] = (None, None)
    try:
        ts: List[float] = []
        zs: List[float] = []
        for line in tf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ts.append(float(row["t"]))
            zs.append(float(row["pose"][2]) * 1000.0)
        res = _descent_band_stats(ts, zs)
    except Exception:
        res = (None, None)
    _KINEMATICS_CACHE[key] = (mtime, res)
    return res


def _aggregate_rollout_list(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_total = len(items)
    n_success = 0
    n_partial = 0
    n_fail = 0
    n_void = 0
    n_unlabelled = 0
    failure_modes: Dict[str, int] = {}
    beh_vals: Dict[str, List[float]] = {k: [] for k in ar.BEHAVIOR_KEYS}
    groups = sorted({x["group"] for x in items})

    for x in items:
        v = str(x.get("verdict") or "").lower()
        suc = x.get("success")
        if suc is True or v in ("success", "pass"):
            n_success += 1
        elif v == "partial":
            n_partial += 1
        elif v == "fail" or suc is False:
            n_fail += 1
        elif v == "void":
            n_void += 1
        else:
            n_unlabelled += 1
        fm = x.get("failure_mode")
        if fm and fm not in ("none", ""):
            failure_modes[fm] = failure_modes.get(fm, 0) + 1
        beh = x.get("behavior") or {}
        for bk in ar.BEHAVIOR_KEYS:
            val = beh.get(bk)
            if isinstance(val, (int, float)):
                beh_vals[bk].append(float(val))

    n_judged = n_success + n_partial + n_fail
    success_rate = round(n_success / n_judged, 4) if n_judged > 0 else None
    behavior_means = {
        bk: (round(sum(vs) / len(vs), 2) if vs else None)
        for bk, vs in beh_vals.items()
    }
    real_vzs = [float(x["descent_vz_mms"]) for x in items if isinstance(x.get("descent_vz_mms"), (int, float))]
    real_dts = [float(x["descent_time_s"]) for x in items if isinstance(x.get("descent_time_s"), (int, float))]
    desc_vz_med = _median_opt(real_vzs)
    desc_dt_med = _median_opt(real_dts)
    return {
        "n_rollouts": n_total,
        "n_judged": n_judged,
        "n_success": n_success,
        "n_partial": n_partial,
        "n_fail": n_fail,
        "n_void": n_void,
        "n_unlabelled": n_unlabelled,
        "success_rate": success_rate,
        "failure_modes": failure_modes,
        "behavior_means": behavior_means,
        "descent_vz_mms": round(desc_vz_med, 1) if desc_vz_med is not None else None,
        "descent_time_s": round(desc_dt_med, 2) if desc_dt_med is not None else None,
        "groups": groups,
        "rollouts": sorted(items, key=lambda r: (r.get("timestamp") or "", r["group"], r["rollout_id"]), reverse=True)[:40],
    }


def scan_rollouts_by_model() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Scan all real hardware rollouts and index them by exact run_dir AND run basename."""
    by_run_dir: Dict[str, List[Dict[str, Any]]] = {}
    by_run_name: Dict[str, List[Dict[str, Any]]] = {}
    all_records: List[Dict[str, Any]] = []
    if not ROLLOUTS_RUNS_ROOT.is_dir():
        return by_run_dir, by_run_name, all_records

    for g_dir in sorted(ROLLOUTS_RUNS_ROOT.iterdir()):
        if not g_dir.is_dir():
            continue
        for r_dir in sorted(g_dir.iterdir()):
            if not (r_dir.is_dir() and r_dir.name.startswith("rollout_")):
                continue
            meta_p = r_dir / "meta.json"
            out_p = r_dir / "outcome.json"
            meta: Dict[str, Any] = {}
            outcome: Dict[str, Any] = {}
            if meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text())
                except Exception:
                    pass
            if out_p.is_file():
                try:
                    outcome = json.loads(out_p.read_text())
                except Exception:
                    pass
            run_dir_raw = str(meta.get("run_dir") or "").strip()
            run_dir_c = to_container_path(run_dir_raw) if run_dir_raw else ""
            run_name = pathlib.Path(run_dir_c).name if run_dir_c else ""
            ckpt_raw = str(meta.get("checkpoint") or outcome.get("checkpoint") or "").strip()
            ckpt_stem = ckpt_raw[:-5] if ckpt_raw.endswith(".ckpt") else ckpt_raw
            ep_match = _EPOCH_RE.search(ckpt_stem)
            desc_vz, desc_dt = _compute_real_descent_speed(r_dir / "target_frame.jsonl")
            rec = {
                "group": g_dir.name,
                "rollout_id": r_dir.name,
                "run_dir": run_dir_c,
                "run_name": run_name,
                "ckpt_stem": ckpt_stem,
                "epoch": int(ep_match.group(1)) if ep_match else None,
                "verdict": outcome.get("verdict") or "unlabelled",
                "success": outcome.get("success"),
                "failure_mode": outcome.get("failure_mode"),
                "behavior": outcome.get("behavior") or {},
                "comment": outcome.get("comment") or meta.get("notes") or "",
                "duration_s": outcome.get("duration_s") or meta.get("duration_s"),
                "descent_vz_mms": desc_vz,
                "descent_time_s": desc_dt,
                "timestamp": outcome.get("started_wall") or meta.get("started_wall") or "",
            }
            all_records.append(rec)
            if run_dir_c:
                by_run_dir.setdefault(run_dir_c, []).append(rec)
            if run_name:
                by_run_name.setdefault(run_name, []).append(rec)

    return by_run_dir, by_run_name, all_records


_ARCHIVE_LOCK = threading.Lock()


def _load_archived_models() -> set:
    if not ARCHIVED_MODELS_JSON.is_file():
        return set()
    try:
        data = json.loads(ARCHIVED_MODELS_JSON.read_text())
        items = data.get("archived", []) if isinstance(data, dict) else []
        return {str(x) for x in items if x}
    except Exception:
        return set()


def save_model_archive_state(run_dir: str, archived: bool) -> Dict[str, Any]:
    run_host = to_host_path(run_dir)
    if not is_safe_model_path(run_host):
        return {"ok": False, "error": "Invalid model run_dir"}
    with _ARCHIVE_LOCK:
        cur = _load_archived_models()
        if archived:
            cur.add(run_dir)
        else:
            cur.discard(run_dir)
        ARCHIVED_MODELS_JSON.parent.mkdir(parents=True, exist_ok=True)
        tmp = ARCHIVED_MODELS_JSON.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"archived": sorted(cur)}, indent=2) + "\n")
        tmp.replace(ARCHIVED_MODELS_JSON)
    return {"ok": True, "run_dir": run_dir, "archived": bool(archived), "n_archived": len(cur)}


_CORE_POLICY_KEYS = {
    "_target_", "n_layer", "n_head", "n_emb", "visual_cond_len", "qkv_bias", "qk_norm",
    "language_conditioned", "pre_norm_modality", "wrist_conditioned", "rgb_encoder_type",
    "rgb_keys", "wrist_encoder_cfg", "flow_batch_ratio", "consistency_batch_ratio",
    "sample_t_mode_flow", "sample_t_mode_consistency", "sample_dt_mode_consistency",
    "sample_target_t_mode", "denoise_timesteps", "diffusion_timestep_embed_dim",
    "diffusion_target_t_embed_dim", "encoder_type", "encoder_output_dim", "horizon",
    "n_action_steps", "n_obs_steps", "num_inference_steps", "shape_meta",
    "proprio_dropout_prob", "pc_obs_steps", "state_history", "use_pc_color",
    "pointnet_type", "downsample_points", "pointcloud_encoder_cfg", "pc_conditioned",
}

_CORE_DATASET_KEYS = {
    "_target_", "zarr_path", "horizon", "pad_before", "pad_after", "seed", "val_ratio",
    "max_train_episodes", "use_wrist_rgb", "use_front_rgb", "wrist_obs_steps",
    "front_obs_steps", "height_mode", "n_obs_steps", "assert_invariants",
    "normalizer_samples", "use_noise_augmentation", "pc_xyz_noise_std",
    "agent_pos_noise_std",
}


def _extract_config_details(run_host: pathlib.Path) -> Optional[Dict[str, Any]]:
    """Extract a scalable, structured training configuration summary from .hydra/config.yaml + .clearml_task.json."""
    cfg_p = run_host / ".hydra" / "config.yaml"
    cml_p = run_host / ".clearml_task.json"
    cfg: Dict[str, Any] = {}
    if cfg_p.is_file():
        try:
            cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}
    cml: Optional[Dict[str, Any]] = None
    if cml_p.is_file():
        try:
            cml = json.loads(cml_p.read_text(encoding="utf-8"))
        except Exception:
            cml = None
    if not cfg and not cml:
        return None

    pol = cfg.get("policy") or {}
    task = cfg.get("task") or {}
    ds = task.get("dataset") or {}
    tr = cfg.get("training") or {}
    opt = cfg.get("optimizer") or {}
    dl = cfg.get("dataloader") or {}
    we = pol.get("wrist_encoder_cfg") or {}
    pce = pol.get("pointcloud_encoder_cfg") or {}
    log_cfg = cfg.get("logging") or {}

    zarr_raw = str(ds.get("zarr_path") or "")
    zarr_name = pathlib.Path(zarr_raw).name if zarr_raw else None

    cj = we.get("color_jitter")
    if isinstance(cj, dict):
        aug_cj = f"b={cj.get('brightness', 0)} c={cj.get('contrast', 0)} s={cj.get('saturation', 0)} h={cj.get('hue', 0)}"
    elif cj:
        aug_cj = str(cj)
    else:
        aug_cj = None

    # Automatically collect ANY extra / non-core policy & dataset flags so future features appear with zero UI changes
    extra_flags: List[Dict[str, str]] = []
    for k, v in pol.items():
        if k not in _CORE_POLICY_KEYS and v is not None and not isinstance(v, (dict, list)):
            extra_flags.append({"scope": "policy", "key": str(k), "value": str(v)})
        elif k not in _CORE_POLICY_KEYS and isinstance(v, list) and len(v) <= 6:
            extra_flags.append({"scope": "policy", "key": str(k), "value": str(v)})
    for k, v in ds.items():
        if k not in _CORE_DATASET_KEYS and v is not None and not isinstance(v, (dict, list)):
            extra_flags.append({"scope": "dataset", "key": str(k), "value": str(v)})
    # Also surface non-default state_mlp_dropout if explicitly set inside pointcloud_encoder_cfg
    if "state_mlp_dropout" in pce:
        extra_flags.append({"scope": "state_mlp", "key": "dropout", "value": str(pce.get("state_mlp_dropout"))})

    target_ds = str(ds.get("_target_") or "")
    dataset_cls = target_ds.rsplit(".", 1)[-1] if target_ds else None

    return {
        "exp_name": str(cfg.get("exp_name") or "") or None,
        "task_name": str(task.get("name") or task.get("task_name") or "") or None,
        "architecture": {
            "n_layer": pol.get("n_layer"),
            "n_head": pol.get("n_head"),
            "n_emb": pol.get("n_emb"),
            "horizon": cfg.get("horizon"),
            "n_obs_steps": cfg.get("n_obs_steps"),
            "n_action_steps": cfg.get("n_action_steps"),
            "state_history": pol.get("state_history"),
            "proprio_dropout_prob": pol.get("proprio_dropout_prob"),
            "state_mlp_size": pce.get("state_mlp_size"),
            "pc_conditioned": pol.get("pc_conditioned"),
            "denoise_timesteps": pol.get("denoise_timesteps"),
            "num_inference_steps": pol.get("num_inference_steps"),
            "flow_ratio": pol.get("flow_batch_ratio"),
            "ct_ratio": pol.get("consistency_batch_ratio"),
        },
        "vision": {
            "rgb_encoder_type": pol.get("rgb_encoder_type"),
            "rgb_model": we.get("model_name"),
            "rgb_frozen": we.get("frozen"),
            "rgb_keys": pol.get("rgb_keys"),
            "color_jitter": aug_cj,
            "random_crop_ratio": we.get("random_crop_ratio"),
            "wrist_encoder_lr": cfg.get("wrist_encoder_lr"),
        },
        "dataset": {
            "class": dataset_cls,
            "zarr_name": zarr_name,
            "height_mode": ds.get("height_mode"),
            "val_ratio": ds.get("val_ratio"),
            "max_train_episodes": ds.get("max_train_episodes"),
            "noise_aug": ds.get("use_noise_augmentation"),
            "agent_pos_noise_std": ds.get("agent_pos_noise_std"),
        },
        "training": {
            "num_epochs": tr.get("num_epochs"),
            "batch_size": dl.get("batch_size"),
            "lr": opt.get("lr"),
            "weight_decay": opt.get("weight_decay"),
            "lr_scheduler": tr.get("lr_scheduler"),
            "seed": tr.get("seed"),
            "use_ema": tr.get("use_ema"),
            "grad_accum": tr.get("gradient_accumulate_every"),
            "wandb_group": log_cfg.get("group"),
        },
        "extra_flags": extra_flags,
        "clearml": {
            "task_id": cml.get("task_id"),
            "task_name": cml.get("task_name"),
            "tags": cml.get("tags"),
            "pulled_at": cml.get("pulled_at"),
        } if cml else None,
    }


def scan_eval_overview() -> Dict[str, Any]:
    """Aggregate offline eval_summary.json + real hardware rollout outcomes across all runs."""
    catalog = scan_models_catalog()
    by_run_dir, by_run_name, _ = scan_rollouts_by_model()
    archived_set = _load_archived_models()

    pinned_by_dir: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    for idx, c in enumerate(catalog.get("curated") or []):
        if not c.get("auto") and str(c.get("name") or "").startswith("[Aktiv"):
            if c["run_dir"] not in pinned_by_dir:
                pinned_by_dir[c["run_dir"]] = (idx, c)

    runs_out: List[Dict[str, Any]] = []
    for r in catalog["runs"]:
        run_host = to_host_path(r["run_dir"])
        eval_p = run_host / "eval_summary.json"
        eval_summary: Optional[Dict[str, Any]] = None
        if eval_p.is_file():
            try:
                eval_summary = json.loads(eval_p.read_text())
            except Exception:
                eval_summary = None
        if eval_summary is not None and (run_host / "eval_traces.json").is_file():
            kin = _compute_trace_kinematics(run_host / "eval_traces.json")
            dry = eval_summary.setdefault("dryrun", {})
            for m_key in ("closed_loop", "open_loop"):
                if m_key in dry and isinstance(dry[m_key], dict) and m_key in kin:
                    for k_name, k_val in kin[m_key].items():
                        dry[m_key].setdefault(k_name, k_val)

        seen_rl_keys: set = set()
        matched_rollouts: List[Dict[str, Any]] = []
        for rec in (by_run_dir.get(r["run_dir"]) or []) + (by_run_name.get(r["run_name"]) or []):
            rk = (rec["group"], rec["rollout_id"])
            if rk not in seen_rl_keys:
                seen_rl_keys.add(rk)
                matched_rollouts.append(rec)
        real_summary = _aggregate_rollout_list(matched_rollouts) if matched_rollouts else None

        # Per-checkpoint breakdown so epoch-sweep plots can pin real rollout markers on exact epochs
        by_ckpt: Dict[str, Dict[str, Any]] = {}
        if matched_rollouts:
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for rec in matched_rollouts:
                ck_key = rec["ckpt_stem"] or "unknown"
                # Match suffix against discovered checkpoints if legacy prefix was added
                for ck in r["checkpoints"]:
                    if ck_key == ck["stem"] or ck_key.endswith(ck["stem"]):
                        ck_key = ck["stem"]
                        break
                grouped.setdefault(ck_key, []).append(rec)
            for ck_key, ck_items in grouped.items():
                ep_m = _EPOCH_RE.search(ck_key)
                agg = _aggregate_rollout_list(ck_items)
                agg["epoch"] = int(ep_m.group(1)) if ep_m else (ck_items[0].get("epoch") if ck_items else None)
                by_ckpt[ck_key] = agg

        if real_summary is not None:
            real_summary["by_ckpt"] = by_ckpt

        pin_entry = pinned_by_dir.get(r["run_dir"])
        runs_out.append({
            **r,
            "archived": r["run_dir"] in archived_set,
            "has_eval": eval_summary is not None,
            "has_traces": (run_host / "eval_traces.json").is_file(),
            "has_report": (run_host / "eval_report.md").is_file(),
            "has_config": (run_host / ".hydra" / "config.yaml").is_file(),
            "config_details": _extract_config_details(run_host),
            "pinned_rank": pin_entry[0] if pin_entry else None,
            "pinned_name": pin_entry[1]["name"] if pin_entry else None,
            "pinned_description": pin_entry[1]["description"] if pin_entry else None,
            "eval_summary": eval_summary,
            "real_rollouts": real_summary,
        })

    # Sort: pinned active test-plan models first in YAML order, then evaluated, then real rollouts, then name
    def _sort_key(item: Dict[str, Any]):
        pin_r = item.get("pinned_rank")
        has_pin = 0 if pin_r is not None else 1
        has_ev = 0 if item["has_eval"] else 1
        has_rl = 0 if item["real_rollouts"] else 1
        ts = (item.get("eval_summary") or {}).get("evaluated_at") or (item.get("eval_summary") or {}).get("timestamp") or ""
        return (has_pin, pin_r if pin_r is not None else 9999, has_ev, has_rl, "" if not ts else "0", item["run_name"])

    runs_out.sort(key=_sort_key)
    n_archived = sum(1 for x in runs_out if x["archived"])
    return {
        "runs": runs_out,
        "n_total": len(runs_out),
        "n_active": len(runs_out) - n_archived,
        "n_archived": n_archived,
        "n_evaluated": sum(1 for x in runs_out if x["has_eval"]),
        "n_with_real_rollouts": sum(1 for x in runs_out if x["real_rollouts"]),
    }


_LEADERBOARD_MODEL_META: Dict[str, Tuple[str, str, str, str]] = {
    "0014_abs_wrist_pc_e30": ("#0014", "State+1", "ABS", "Wrist + Top-PC (To=2)"),
    "0032_abs_wrist_pc_inv_ctrl_k20_e70": ("#0032", "inv_ctrl_k20", "ABS", "Wrist + Top-PC (To=2)"),
    "0033_rel_wrist_hdelta_to4_e70": ("#0033", "inv_ctrl_k20", "REL", "Wrist + Δz (To=4)"),
    "0035_rel_wrist_pc_to4_e70": ("#0035", "inv_ctrl_k20", "REL", "Wrist + Top-PC (To=4)"),
    "0039_rel_wrist_only_to4_e70": ("#0039", "inv_ctrl_k20", "REL", "Wrist-only (To=4)"),
    "0040_abs_wrist_only_to4_e40": ("#0040", "inv_ctrl_k20", "ABS", "Wrist-only (To=4)"),
    "0045_abs_wrist_hdelta_to4_e50": ("#0045", "inv_ctrl_k20", "ABS", "Wrist + Δz (To=4)"),
    "0050_rel_flare_off20_dyn_geom_e60": ("#0050", "inv_ctrl_k20", "REL", "Wrist + Δz + FLARE (To=4)"),
    "0052_abs_flare_off20_dyn_e70": ("#0052", "inv_ctrl_k20", "ABS", "Wrist + Δz + FLARE (To=4)"),
}


def build_eval_leaderboard(since: str = "") -> Dict[str, Any]:
    """Compute a condition-balanced (macro-averaged) hardware rollout leaderboard."""
    since_ts = 0.0
    if since and since.lower() != "all":
        if since.lower() == "today":
            since_ts = datetime.datetime.combine(datetime.date.today(), datetime.time.min).timestamp()
        else:
            try:
                since_ts = datetime.datetime.strptime(since, "%Y-%m-%d").timestamp()
            except ValueError:
                since_ts = 0.0

    runs_root = REPO_ROOT / "data" / "rollouts" / "runs"
    by_model_cond: Dict[str, Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    unlabelled_by_model: Dict[str, int] = collections.Counter()
    failure_by_model: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    all_conds_set = set()

    if runs_root.is_dir():
        for rdir in sorted(runs_root.glob("*/rollout_*")):
            mf = rdir / "meta.json"
            if not mf.is_file():
                continue
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            started_unix = float(meta.get("started_unix") or mf.stat().st_mtime)
            if since_ts > 0.0 and max(started_unix, mf.stat().st_mtime) < since_ts:
                continue

            sf = rdir / "summary.json"
            of = rdir / "outcome.json"
            summary = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {}
            outcome = json.loads(of.read_text(encoding="utf-8")) if of.is_file() else {}

            n_chunks = int((summary.get("counts") or {}).get("chunks", 0))
            verdict = str(outcome.get("verdict") or "").strip().lower()
            if not verdict:
                if outcome.get("success") is True:
                    verdict = "success"
                elif outcome.get("success") is False:
                    verdict = "fail"
                else:
                    verdict = "unlabelled"
            if verdict == "pass":
                verdict = "success"

            if n_chunks == 0 and verdict == "unlabelled":
                continue
            if verdict == "void":
                continue

            model = rdir.parent.name
            if verdict == "unlabelled":
                unlabelled_by_model[model] += 1
                continue

            scene = str(outcome.get("scene") or meta.get("scene") or "unknown")
            layer = str(outcome.get("foil_layer") or meta.get("foil_layer") or "").strip().upper()
            pc = str(outcome.get("plan_code") or meta.get("plan_code") or "")
            m_pos = re.search(r"-(P[1-5])-", pc)
            pos = m_pos.group(1) if m_pos else (
                str(meta.get("start_position")) if re.fullmatch(r"P[1-5]", str(meta.get("start_position") or "")) else "P1"
            )
            out_cond = str(outcome.get("conditions") or "").strip()
            txt = " ".join([
                out_cond if out_cond else str(meta.get("notes") or ""),
                str(outcome.get("comment") or ""),
                " ".join(str(t) for t in (outcome.get("tags") or [])),
            ]).lower()
            mode = "Retry" if "retry" in txt else "Normal"
            cond = f"{scene} · {layer} · {pos} · {mode}" if layer else f"{scene} · {pos} · {mode}"
            all_conds_set.add(cond)

            dur = summary.get("duration_s")
            by_model_cond[model][cond].append({
                "verdict": verdict,
                "mode": mode,
                "dur_s": float(dur) if dur is not None else None,
            })
            if verdict in ("fail", "partial"):
                fm = str(outcome.get("failure_mode") or "other")
                cm = str(outcome.get("comment") or "").strip().lower()
                tag = "part_lifted" if "part_lifted" in cm else fm
                failure_by_model[model][tag] += 1

    all_conds = sorted(all_conds_set)
    rows: List[Dict[str, Any]] = []
    for model in sorted(set(by_model_cond.keys()) | set(unlabelled_by_model.keys())):
        cmap = by_model_cond.get(model, {})
        cond_entries = []
        cond_rates = []
        n_judged = 0
        n_succ = 0
        n_partial = 0
        n_fail = 0
        durs_norm: List[float] = []
        durs_ret: List[float] = []

        for c in sorted(cmap.keys()):
            items = cmap[c]
            s_cnt = sum(1 for x in items if x["verdict"] == "success")
            p_cnt = sum(1 for x in items if x["verdict"] == "partial")
            f_cnt = sum(1 for x in items if x["verdict"] == "fail")
            rate = s_cnt / len(items)
            cond_rates.append(rate)
            n_judged += len(items)
            n_succ += s_cnt
            n_partial += p_cnt
            n_fail += f_cnt
            for x in items:
                if x["dur_s"] is not None:
                    (durs_ret if x["mode"] == "Retry" else durs_norm).append(x["dur_s"])
            cond_entries.append({
                "condition": c,
                "success": s_cnt,
                "partial": p_cnt,
                "fail": f_cnt,
                "total": len(items),
                "rate_pct": round(100.0 * rate, 1),
            })

        macro_pct = round(100.0 * sum(cond_rates) / len(cond_rates), 1) if cond_rates else None
        raw_pct = round(100.0 * n_succ / n_judged, 1) if n_judged else None
        short, ds, space, sens = _LEADERBOARD_MODEL_META.get(model, (model, "?", "?", "?"))
        top_fails = [f"{k} ({v})" for k, v in failure_by_model[model].most_common(2)]

        rows.append({
            "model": model,
            "short": short,
            "dataset": ds,
            "space": space,
            "sensors": sens,
            "macro_success_pct": macro_pct,
            "raw_success_pct": raw_pct,
            "n_conditions": len(cond_entries),
            "n_judged": n_judged,
            "n_success": n_succ,
            "n_partial": n_partial,
            "n_fail": n_fail,
            "n_unlabelled": int(unlabelled_by_model.get(model, 0)),
            "avg_dur_normal_s": round(sum(durs_norm) / len(durs_norm), 1) if durs_norm else None,
            "avg_dur_retry_s": round(sum(durs_ret) / len(durs_ret), 1) if durs_ret else None,
            "top_failures": top_fails,
            "conditions": cond_entries,
        })

    rows.sort(
        key=lambda r: (
            r["macro_success_pct"] if r["macro_success_pct"] is not None else -1.0,
            r["n_conditions"],
            -(r["avg_dur_normal_s"] or 999.0),
        ),
        reverse=True,
    )
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    return {
        "ok": True,
        "since": since or "all",
        "conditions": all_conds,
        "rows": rows,
        "total_judged": sum(r["n_judged"] for r in rows),
    }


def read_eval_artifact(run_dir: str, filename: str) -> Tuple[int, Dict[str, Any]]:
    run_host = to_host_path(run_dir)
    if not is_safe_model_path(run_host):
        return 403, {"ok": False, "error": "Invalid model run_dir"}
    p = run_host / filename
    if not p.is_file():
        return 404, {"ok": False, "error": f"{filename} not found for {run_host.name}"}
    try:
        if filename.endswith(".json"):
            return 200, {"ok": True, "data": json.loads(p.read_text(encoding="utf-8"))}
        return 200, {"ok": True, "text": p.read_text(encoding="utf-8")}
    except Exception as exc:
        return 500, {"ok": False, "error": f"Failed to read {filename}: {exc}"}


def _normalize_hostname(raw: str) -> str:
    h = (raw or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        if end != -1:
            h = h[1:end]
    elif ":" in h:
        h = h.rsplit(":", 1)[0]
    return h.rstrip(".")


class WorkbenchApp:
    def __init__(
        self,
        bridge_port: int = 8791,
        bind_host: str = "127.0.0.1",
        allowed_hosts: Optional[Iterable[str]] = None,
    ):
        self.session_token = secrets.token_urlsafe(24)
        self.bridge_port = bridge_port
        self.bind_host = bind_host
        self.allowed_hosts = {"127.0.0.1", "localhost"}
        self._allowed_hosts_lock = threading.Lock()
        for h in allowed_hosts or ():
            self.add_allowed_host(h)
        if bind_host not in ("127.0.0.1", "localhost"):
            self.add_allowed_host(bind_host)
            sys_host = _normalize_hostname(socket.gethostname())
            if sys_host:
                self.add_allowed_host(sys_host)
                self.add_allowed_host(f"{sys_host}.local")
        self.bridge = BridgeClient(bridge_port)
        self.procs = {
            "bridge": ManagedDockerProcess("bridge"),
            "policy": ManagedDockerProcess("policy"),
            "logger": ManagedDockerProcess("logger"),
            "recorder": ManagedDockerProcess("recorder"),
            "dagger": ManagedDockerProcess("dagger"),
            "bg_build": ManagedDockerProcess("bg_build"),
            "bg_viewer": ManagedDockerProcess("bg_viewer"),
            "eval": ManagedDockerProcess("eval"),
        }
        self._gate_lock = threading.Lock()
        self.last_stop_ms: Optional[float] = None
        self.last_gate_action: Optional[str] = None
        self.mock_mode: bool = False
        for slot in ("logger", "policy", "recorder", "dagger"):
            self.procs[slot]._reap_pidfile()

    def add_allowed_host(self, host: str) -> None:
        norm = _normalize_hostname(host)
        if norm and norm != "0.0.0.0":
            with self._allowed_hosts_lock:
                self.allowed_hosts.add(norm)

    def is_allowed_host(self, host: str) -> bool:
        norm = _normalize_hostname(host)
        if not norm:
            return False
        with self._allowed_hosts_lock:
            return norm in self.allowed_hosts

    def ensure_bridge(self):
        health = self.bridge.get_json("/health", timeout=0.4)
        if health and health.get("ok"):
            return
        # Clean up any leftover bridge from an earlier ungraceful exit before starting one
        try:
            subprocess.run(
                ["docker", "exec", CONTAINER_NAME, "bash", "-c", "pkill -f workbench_ros_bridge.py 2>/dev/null || true"],
                timeout=3.0,
                check=False,
                capture_output=True,
            )
        except Exception:
            pass
        cmd = f"exec /usr/bin/python3 /ros2_ws/third_party/ManiFlow_Policy/ManiFlow/workbench_ros_bridge.py --port {self.bridge_port}"
        self.procs["bridge"].start(cmd, {"port": self.bridge_port})

    def shutdown(self):
        for slot in ("bg_build", "bg_viewer", "recorder", "dagger", "logger", "policy", "bridge"):
            try:
                self.procs[slot].stop(timeout_s=2.5)
            except Exception:
                pass

    def start_bg_build(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if not BG_VENV_PYTHON.is_file():
            return {"ok": False, "error": f"Behavior Graphs venv not found at {BG_VENV_PYTHON}"}
        group = str(body.get("group") or "").strip()
        if not group or "/" in group or ".." in group or not (ROLLOUTS_RUNS_ROOT / group).is_dir():
            return {"ok": False, "error": f"Rollout group not found: {group!r}"}
        feature_mode = str(body.get("feature_mode") or "auto").strip()
        allowed_modes = (
            "auto",
            "policy_embedding",
            "dinov3_patch",
            "state_dinov3",
            "dinov3_pooled",
            "dino_patch",
            "dino_pooled",
            "state",
            "state_action",
        )
        if feature_mode not in allowed_modes:
            return {"ok": False, "error": f"Invalid feature_mode: {feature_mode!r}"}

        # Fail fast before spawning export if requested feature source is unavailable
        if feature_mode == "policy_embedding":
            src_dir = ROLLOUTS_RUNS_ROOT / group
            has_online = any(
                rd.is_dir() and rd.name.startswith("rollout_") and (rd / "embeddings.npz").is_file()
                for rd in src_dir.iterdir()
            )
            emb_dir = BG_DATA_ROOT / "rollouts" / group / "policy_embeddings"
            has_exported_online = emb_dir.is_dir() and any(
                p.stem not in _BG_BAKED_VISION_LAYERS for p in emb_dir.glob("*.npz")
            )
            if not has_online and not has_exported_online:
                return {
                    "ok": False,
                    "error": (
                        f"'{group}' hat keine Online-DiTX-Embeddings (Legacy-Rollout ohne embeddings.npz). "
                        "Bitte 'DINOv3 2×2 Patch Grid', 'State + DINOv3' oder 'Proprioception + Actions' wählen."
                    ),
                }
        if feature_mode in ("dinov3_patch", "state_dinov3", "dinov3_pooled", "dino_patch", "dino_pooled"):
            if not _bg_dinov3_ready():
                return {
                    "ok": False,
                    "error": (
                        "DINOv3 benötigt torch + timm in third_party/behavior_graphs/.venv "
                        "(uv pip install --python third_party/behavior_graphs/.venv/bin/python torch timm)."
                    ),
                }
        k = max(2, min(40, int(body.get("k", 8))))
        window_width = max(1, min(30, int(body.get("window_width", 5))))
        window_stride = max(1, min(15, int(body.get("window_stride", 2))))
        layer = str(body.get("layer") or "").strip()
        export_video = bool(body.get("export_video", True))
        overwrite_video = bool(body.get("overwrite_video", False))

        cmd = [
            str(BG_VENV_PYTHON),
            "-u",
            str(BG_EXPORT_SCRIPT),
            "--group", group,
            "--build",
            "--feature-mode", feature_mode,
            "--k", str(k),
            "--window-width", str(window_width),
            "--window-stride", str(window_stride),
        ]
        if layer:
            cmd += ["--layer", layer]
        if not export_video:
            cmd.append("--no-video")
        if overwrite_video:
            cmd.append("--overwrite-video")

        st = self.procs["bg_build"].start(
            "",
            {"group": group, "feature_mode": feature_mode, "k": k, "window_width": window_width},
            host_cmd=cmd,
        )
        return {"ok": True, "process": st}

    def start_bg_viewer(self) -> Dict[str, Any]:
        if not BG_VENV_PYTHON.is_file():
            return {"ok": False, "error": f"Behavior Graphs venv not found at {BG_VENV_PYTHON}"}
        if not BG_LAUNCHER.is_file():
            return {"ok": False, "error": f"Launcher script not found at {BG_LAUNCHER}"}
        status = scan_behavior_graphs_status(check_viewer_health=False)
        if status["total_built_runs"] == 0:
            return {
                "ok": False,
                "error": "Noch kein Behavior Graph gebaut — bitte zuerst 'Export & Build Graph' ausführen.",
            }
        if self.procs["bg_viewer"].is_running():
            return {
                "ok": True,
                "process": self.procs["bg_viewer"].status(),
                "url": f"http://127.0.0.1:{BG_VIEWER_PORT}",
            }
        st = self.procs["bg_viewer"].start(
            "",
            {"port": BG_VIEWER_PORT, "url": f"http://127.0.0.1:{BG_VIEWER_PORT}"},
            host_cmd=["bash", str(BG_LAUNCHER)],
        )
        return {"ok": True, "process": st, "url": f"http://127.0.0.1:{BG_VIEWER_PORT}"}

    def start_policy(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(body.get("mode") or "deploy_relative").strip()
        if mode not in ("deploy", "deploy_relative", "mock"):
            return {"ok": False, "error": f"Unknown mode '{mode}'"}

        use_progress = bool(body.get("use_progress", True))
        prog_ckpt = to_container_path(str(body.get("progress_checkpoint") or "/ros2_ws/data/training/models/progress_heads/prg_0008_mt_sqrt_inv/best_progress_head.pt"))
        if prog_ckpt and not is_safe_model_path(to_host_path(prog_ckpt)):
            return {"ok": False, "error": "Invalid progress checkpoint path"}
        prog_thresh = float(body.get("progress_threshold", 0.75))
        ema_alpha = float(body.get("ema_alpha", 0.35))
        enable_stop = bool(body.get("enable_stop", False))

        # Clear stale charts in bridge when launching a new policy/mock
        self.bridge.post_json("/reset", {})

        if mode == "mock":
            ep = int(body.get("episode", 275))
            hz = float(body.get("hz", 20.0))
            stride = int(body.get("stride", 4))
            store = "rollouts" if str(body.get("store")) == "rollouts" else "demos"
            loop = bool(body.get("loop", False))
            args = [
                "/ros2_ws/venv/bin/python",
                "-u",
                "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow/mock_progress_deploy.py",
                "--checkpoint", sh_q(prog_ckpt),
                "--store", sh_q(store),
                "--episode", str(ep),
                "--hz", str(hz),
                "--stride", str(stride),
                "--threshold", str(prog_thresh),
                "--ema-alpha", str(ema_alpha),
            ]
            if enable_stop:
                args.append("--enable-stop")
            if loop:
                args.append("--loop")
            cmd = "exec " + " ".join(args)
            st = self.procs["policy"].start(cmd, {"mode": "mock", "episode": ep, "checkpoint": prog_ckpt})
            return {"ok": True, "process": st}

        run_dir = to_container_path(str(body.get("run_dir") or ""))
        ckpt_file = str(body.get("ckpt_file") or "").strip()
        if not run_dir or not ckpt_file:
            return {"ok": False, "error": "run_dir and ckpt_file are required"}
        ckpt_host = to_host_path(run_dir) / "checkpoints" / f"{ckpt_file}.ckpt"
        if not is_safe_model_path(ckpt_host) or not ckpt_host.is_file():
            return {"ok": False, "error": f"Checkpoint not found: {ckpt_host}"}

        steps = int(body.get("inference_steps", 10))
        script = "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow/deploy_relative.py" if mode == "deploy_relative" else "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow/deploy.py"
        args = [
            "/ros2_ws/venv/bin/python",
            "-u",
            script,
            "--run-dir", sh_q(run_dir),
            "--ckpt-file", sh_q(ckpt_file),
            "--inference-steps", str(steps),
            "--progress-checkpoint", sh_q(prog_ckpt),
            "--progress-threshold", str(prog_thresh),
            "--ema-alpha", str(ema_alpha),
        ]
        if use_progress:
            args.append("--use-progress")
        if enable_stop:
            args.append("--enable-stop")
        cmd = "cd /ros2_ws/third_party/ManiFlow_Policy/ManiFlow && exec " + " ".join(args)
        st = self.procs["policy"].start(cmd, {"mode": mode, "run_dir": run_dir, "ckpt_file": ckpt_file, "use_progress": use_progress})
        return {"ok": True, "process": st}

    def start_logger(self, body: Dict[str, Any]) -> Dict[str, Any]:
        ckpt = str(body.get("ckpt") or "").strip()
        label = str(body.get("label") or ckpt).strip()
        if not ckpt:
            return {"ok": False, "error": "--ckpt name is required for log_rollout.py"}
        run_dir = to_container_path(str(body.get("run_dir") or ""))
        steps = body.get("inference_steps")
        notes = str(body.get("notes") or "").strip()
        bag_wrist = bool(body.get("bag_wrist", True))
        log_pc = bool(body.get("log_pc", True))
        customer_clip = bool(body.get("customer_clip", False))

        if customer_clip:
            self.start_customer_cam()

        args = [
            "/usr/bin/python3",
            "-u",
            "/ros2_ws/data/rollouts/tools/log_rollout.py",
            "--ckpt", sh_q(ckpt),
            "--label", sh_q(label),
        ]
        if run_dir:
            args += ["--run-dir", sh_q(run_dir)]
        if steps is not None and str(steps).isdigit():
            args += ["--inference-steps", str(int(steps))]
        if notes:
            args += ["--notes", sh_q(notes)]
        if not bag_wrist:
            args.append("--no-bag-wrist")
        if not log_pc:
            args.append("--no-pc")
        if customer_clip:
            args.append("--customer-clip")
        cmd = "exec " + " ".join(args)
        meta = {
            "ckpt": ckpt,
            "label": label,
            "run_dir": run_dir,
            "inference_steps": int(steps) if steps is not None and str(steps).isdigit() else None,
            "notes": notes,
            "bag_wrist": bag_wrist,
            "log_pc": log_pc,
            "customer_clip": customer_clip,
        }
        st = self.procs["logger"].start(cmd, meta, as_host_user=True)
        return {"ok": True, "process": st}

    def start_customer_cam(self) -> Dict[str, Any]:
        script = REPO_ROOT / "data" / "rollouts" / "tools" / "start_customer_realsense.sh"
        try:
            cp = subprocess.run(
                ["bash", str(script)],
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            out = (cp.stdout or "").strip()
            err = (cp.stderr or "").strip()
            if cp.returncode != 0:
                return {"ok": False, "error": err or out or f"exit {cp.returncode}"}
            return {"ok": True, "output": out}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def stop_customer_cam(self) -> Dict[str, Any]:
        try:
            subprocess.run(
                ["docker", "rm", "-f", "customer_realsense"],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def gate_start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._gate_lock:
            direct = bool(body.get("direct", False))
            goto_only = bool(body.get("goto", False))
            pos = str(body.get("position", "P1")).upper().strip()
            height = str(body.get("height", "mitte")).lower().strip()
            if not direct and (pos not in POSITIONEN or height not in VALID_HEIGHTS):
                return {"ok": False, "error": f"Invalid start pose {pos}/{height}"}

            # Sync optional structured conditions (bauteil, folienlage, notes, position, height)
            preset_patch = {k: body[k] for k in ("boxhoehe", "bauteil", "position", "folienlage", "notes") if k in body}
            preset_patch.setdefault("position", pos)
            preset_patch.setdefault("boxhoehe", height)
            preset = el.write_active_preset(preset_patch)
            derived = el.derive_slot_fields(
                preset.get("boxhoehe"),
                preset.get("bauteil"),
                preset.get("position"),
                preset.get("folienlage"),
            )
            cond_payload = {
                **preset,
                **derived,
                "start_mode": "direct" if direct else "rollout_gate",
            }

            if self.procs["dagger"].is_running() and self.procs["dagger"].meta.get("mode") == "mock":
                MOCK_DAGGER_CMD_FILE.write_text(
                    json.dumps({"cmd": "goto" if goto_only else "start", "position": pos, "height": height}),
                    encoding="utf-8",
                )
                self.last_gate_action = f"{'goto' if goto_only else 'start'}:{pos}:{height}"
                return {"ok": True, "mock": True, "action": self.last_gate_action}

            self.ensure_bridge()
            self.bridge.post_json("/condition/set", cond_payload)

            # Preflight: log_rollout.py stays running permanently across rollouts and
            # only restarts if export parameters changed.
            if bool(body.get("auto_start_logger", False)) and not goto_only:
                l_cfg = body.get("logger_cfg") or {}
                desired_ckpt = str(l_cfg.get("ckpt") or "").strip()
                desired_label = str(l_cfg.get("label") or desired_ckpt).strip()
                desired_run_dir = to_container_path(str(l_cfg.get("run_dir") or ""))
                desired_steps_raw = l_cfg.get("inference_steps")
                desired_steps = int(desired_steps_raw) if desired_steps_raw is not None and str(desired_steps_raw).isdigit() else None
                desired_notes = str(l_cfg.get("notes") or "").strip()
                desired_bag = bool(l_cfg.get("bag_wrist", True))
                desired_pc = bool(l_cfg.get("log_pc", True))
                desired_cust = bool(l_cfg.get("customer_clip", False))
                desired_meta = {
                    "ckpt": desired_ckpt,
                    "label": desired_label,
                    "run_dir": desired_run_dir,
                    "inference_steps": desired_steps,
                    "notes": desired_notes,
                    "bag_wrist": desired_bag,
                    "log_pc": desired_pc,
                    "customer_clip": desired_cust,
                }
                need_start = not self.procs["logger"].is_running()
                if not need_start and desired_ckpt and self.procs["logger"].meta != desired_meta:
                    self.procs["logger"].stop()
                    need_start = True

                if need_start:
                    res = self.start_logger(l_cfg)
                    if not res.get("ok"):
                        return res
                    deadline = time.time() + 2.5
                    while time.time() < deadline:
                        if self.procs["logger"].has_log_matching("waiting for /policy_gate"):
                            break
                        time.sleep(0.1)
                    time.sleep(0.45)

            if direct:
                ok, res = self.bridge.post_json("/gate/direct", {"active": True})
                self.last_gate_action = "direct:true"
            else:
                ok, res = self.bridge.post_json("/gate/start", {"position": pos, "height": height, "goto": goto_only})
                self.last_gate_action = f"{'goto' if goto_only else 'start'}:{pos}:{height}"
            return {"ok": ok, **res}

    def gate_stop(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.procs["dagger"].is_running() and self.procs["dagger"].meta.get("mode") == "mock":
            MOCK_DAGGER_CMD_FILE.write_text(json.dumps({"cmd": "stop"}), encoding="utf-8")
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_stop_ms = dt_ms
            self.last_gate_action = "stop"
            return {"ok": True, "bridge_ok": True, "mock": True, "roundtrip_ms": dt_ms}
        ok, res = self.bridge.post_json("/gate/stop", {}, timeout=0.6)
        if not ok and not self.mock_mode:
            # Emergency direct docker fallback if bridge somehow dropped
            try:
                subprocess.Popen(
                    [
                        "docker", "exec", CONTAINER_NAME, "bash", "-c",
                        "source /opt/ros/jazzy/setup.bash && ros2 topic pub --once /policy_gate std_msgs/msg/Bool '{data: false}' >/dev/null 2>&1"
                    ]
                )
            except Exception:
                pass
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_stop_ms = dt_ms
        self.last_gate_action = "stop"
        return {"ok": True, "bridge_ok": ok, "roundtrip_ms": dt_ms, **res}

    def start_recorder(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(body.get("mode") or ("mock" if self.mock_mode else "hardware"))
        col = str(body.get("collection") or el.read_active_preset().get("collection") or "test_collection")
        auto = bool(body.get("auto", True))
        if self.procs["dagger"].is_running():
            self.procs["dagger"].stop()
        if mode == "mock":
            host_cmd = ["/usr/bin/python3", "-u", str(MOCK_RECORD_SCRIPT)]
            if auto:
                host_cmd.append("--auto")
            st = self.procs["recorder"].start("", {"mode": "mock", "collection": "_mock_demo", "auto": auto}, host_cmd=host_cmd)
            return {"ok": True, "process": st}
        if mode == "hardware":
            bash = f"cd /ros2_ws/data/recording/record_utils; export RECORD_FOLLOW_PRESET=1 FOLDER_NAME={sh_q(col)}; exec /usr/bin/python3 -u record.py"
            st = self.procs["recorder"].start(bash, {"mode": "hardware", "collection": col}, as_host_user=True)
            return {"ok": True, "process": st}
        return {"ok": False, "error": f"Unknown recorder mode: {mode}"}

    def start_dagger(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(body.get("mode") or ("mock" if self.mock_mode else "hardware"))
        col = str(body.get("collection") or el.read_active_preset().get("collection") or "test_collection")
        if self.procs["recorder"].is_running():
            self.procs["recorder"].stop()
        if mode == "mock":
            host_cmd = ["/usr/bin/python3", "-u", str(MOCK_DAGGER_SCRIPT)]
            st = self.procs["dagger"].start("", {"mode": "mock", "collection": "_mock_demo"}, host_cmd=host_cmd)
            return {"ok": True, "process": st}
        if mode == "hardware":
            bash = (
                f"cd /ros2_ws/data/recording/record_utils; "
                f"export RECORD_FOLLOW_PRESET=1 KEEP_FAILED_EPISODES=1 FOLDER_NAME={sh_q(col)}; "
                f"exec /usr/bin/python3 -u record_dagger.py"
            )
            st = self.procs["dagger"].start(bash, {"mode": "hardware", "collection": col}, as_host_user=True)
            return {"ok": True, "process": st}
        return {"ok": False, "error": f"Unknown dagger mode: {mode}"}

    def send_dagger_cmd(self, body: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(body.get("cmd") or "").strip().lower()
        pos = str(body.get("position") or el.read_active_preset().get("position") or "P1").upper()
        height = str(body.get("height") or el.read_active_preset().get("boxhoehe") or "mitte").lower()
        if not cmd:
            return {"ok": False, "error": "cmd required"}

        if self.procs["dagger"].meta.get("mode") == "mock" or (self.mock_mode and not self.procs["bridge"].is_running()):
            if not self.procs["dagger"].is_running():
                self.start_dagger({"mode": "mock"})
                time.sleep(0.2)
            MOCK_DAGGER_CMD_FILE.write_text(
                json.dumps({"cmd": cmd, "position": pos, "height": height}),
                encoding="utf-8",
            )
            return {"ok": True, "mock": True, "cmd": cmd, "position": pos, "height": height}

        self.ensure_bridge()
        if cmd in ("goto", "approach_and_start"):
            # Drive arm + open hand via rollout_gate (goto); if approach_and_start wait briefly or trigger in UI
            ok, res = self.bridge.post_json("/gate/start", {"position": pos, "height": height, "goto": True})
            return {"ok": ok, "cmd": cmd, **res}
        ok, res = self.bridge.post_json("/dagger/cmd", {"cmd": cmd})
        return {"ok": ok, **res}

    def start_eval(self, body: Dict[str, Any]) -> Dict[str, Any]:
        run_dir = to_container_path(str(body.get("run_dir") or "").strip())
        if not run_dir:
            return {"ok": False, "error": "run_dir is required"}
        run_host = to_host_path(run_dir)
        if not is_safe_model_path(run_host) or not (run_host / "checkpoints").is_dir():
            return {"ok": False, "error": f"Invalid run_dir or missing checkpoints/: {run_host}"}
        if self.procs["eval"].is_running():
            return {"ok": False, "error": "An offline evaluation is already running — stop it first or wait for completion."}

        n_batches = max(4, min(200, int(body.get("n_batches", 16))))
        ablate_batches = max(4, min(100, int(body.get("ablate_batches", 12))))
        dryrun_episodes = max(0, min(10, int(body.get("dryrun_episodes", 5))))
        ckpt = str(body.get("ckpt") or "").strip()
        skip_sweep = bool(body.get("skip_sweep", False))
        skip_dryrun = bool(body.get("skip_dryrun", False))

        args = [
            "/ros2_ws/venv/bin/python",
            "-u",
            "/ros2_ws/third_party/ManiFlow_Policy/ManiFlow/scripts/eval_run.py",
            "--run-dir", sh_q(run_dir),
            "--n-batches", str(n_batches),
            "--ablate-batches", str(ablate_batches),
            "--dryrun-episodes", str(dryrun_episodes),
        ]
        if ckpt:
            args += ["--ckpt", sh_q(ckpt)]
        if skip_sweep:
            args.append("--skip-sweep")
        if skip_dryrun:
            args.append("--skip-dryrun")

        cmd = (
            "export PYTHONPATH=/ros2_ws/third_party/ManiFlow_Policy/ManiFlow:${PYTHONPATH:-} && "
            "exec " + " ".join(args)
        )
        st = self.procs["eval"].start(
            cmd,
            {"run_dir": run_dir, "run_name": run_host.name, "ckpt": ckpt or "auto", "n_batches": n_batches},
        )
        return {"ok": True, "process": st}


def sh_q(val: str) -> str:
    return "'" + str(val).replace("'", "'\"'\"'") + "'"


class _ReuseTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(app: WorkbenchApp):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_bytes(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, obj: Dict[str, Any]):
            self._send_bytes(code, "application/json; charset=utf-8", json.dumps(obj).encode("utf-8"))

        def _is_localhost_req(self) -> bool:
            host = _normalize_hostname(self.headers.get("Host") or "")
            if not app.is_allowed_host(host):
                return False
            origin = self.headers.get("Origin")
            if origin:
                parsed = urllib.parse.urlparse(origin)
                if parsed.scheme not in ("http", "https"):
                    return False
                if not app.is_allowed_host(parsed.hostname or ""):
                    return False
            return True

        def _check_post_auth(self) -> bool:
            if not self._is_localhost_req():
                self._send_json(403, {"ok": False, "error": "Forbidden host/origin"})
                return False
            if self.headers.get("X-WB-Token") != app.session_token:
                self._send_json(403, {"ok": False, "error": "Invalid X-WB-Token"})
                return False
            return True

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(min(n, 262144)).decode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            query = self.path.split("?", 1)[1] if "?" in self.path else ""

            if path == "/api/session":
                if not self._is_localhost_req():
                    self._send_json(403, {"ok": False, "error": "Forbidden host/origin"})
                    return
                self._send_json(200, {"ok": True, "token": app.session_token})
                return

            if path == "/api/config":
                catalog = scan_models_catalog()
                self._send_json(200, {
                    "ok": True,
                    "mock_mode": app.mock_mode,
                    "positions": [{"code": k, "label": v} for k, v in POSITIONEN.items()],
                    "heights": list(VALID_HEIGHTS),
                    "verdicts": list(ar.VERDICTS),
                    "failure_modes": list(ar.FAILURE_MODES),
                    "behavior_keys": list(ar.BEHAVIOR_KEYS),
                    "vocabulary": es.condition_catalog_dict(),
                    "preset": el.read_active_preset(),
                    "collections": es.list_collections(),
                    "catalog": catalog,
                })
                return

            if path == "/api/state":
                ros = app.bridge.get_json("/state") or {"ok": False, "cameras": {"wrist": {"source": "OFFLINE"}, "front": {"source": "OFFLINE"}, "customer": {"source": "OFFLINE"}}}
                rec_status = el.read_recorder_status()
                dagger_telem = el.read_json(MOCK_DAGGER_TELEMETRY, None)
                if dagger_telem and time.time() - float(dagger_telem.get("t") or 0) > 10.0:
                    dagger_telem = None  # stale file from an old mock run
                if dagger_telem and not ros.get("ok"):
                    ros = {
                        "ok": True,
                        "mock_local": True,
                        "latest": {"progress": float(dagger_telem.get("progress") or 0.0), "state_id": dagger_telem.get("state_id"), "state_name": dagger_telem.get("state_name"), "dt": 0.0},
                        "ee_latest": {"z": dagger_telem.get("ee_z")},
                        "gate": {"status": dagger_telem.get("gate_status", "idle"), "detail": dagger_telem.get("gate_detail", "")},
                        "cameras": {
                            "wrist": {"source": "MOCK" if MOCK_LIVE_WRIST.is_file() else "WAITING", "age_s": 0.1},
                            "front": {"source": "MOCK" if MOCK_LIVE_FRONT.is_file() else "WAITING", "age_s": 0.1},
                        },
                    }
                last_ep = None
                if rec_status.get("last_episode_dir"):
                    lp = pathlib.Path(str(rec_status["last_episode_dir"]))
                    last_ep = {
                        "collection": lp.parent.name,
                        "episode": lp.name,
                        "status": el.status_of(lp),
                        "has_start": (lp / el.PREVIEW_START).is_file() or (lp / "front_rgb").is_dir(),
                        "has_end": (lp / el.PREVIEW_END).is_file() or (lp / "front_rgb").is_dir(),
                    }
                self._send_json(200, {
                    "ok": True,
                    "mock_mode": app.mock_mode,
                    "processes": {k: v.status() for k, v in app.procs.items()},
                    "last_stop_ms": app.last_stop_ms,
                    "last_gate_action": app.last_gate_action,
                    "ros": ros,
                    "preset": el.read_active_preset(),
                    "recorder": rec_status,
                    "last_episode": last_ep,
                })
                return

            if path == "/api/cam/wrist.jpg":
                raw = app.bridge.get_bytes("/cam/wrist.jpg")
                if not raw and MOCK_LIVE_WRIST.is_file():
                    raw = MOCK_LIVE_WRIST.read_bytes()
                if raw:
                    self._send_bytes(200, "image/jpeg", raw)
                else:
                    self._send_json(503, {"ok": False, "error": "bridge offline"})
                return

            if path == "/api/cam/customer.jpg":
                raw = app.bridge.get_bytes("/cam/customer.jpg")
                if raw:
                    self._send_bytes(200, "image/jpeg", raw)
                else:
                    self._send_json(503, {"ok": False, "error": "bridge offline"})
                return

            if path == "/api/cam/front.jpg":
                raw = app.bridge.get_bytes("/cam/front.jpg")
                if not raw and MOCK_LIVE_FRONT.is_file():
                    raw = MOCK_LIVE_FRONT.read_bytes()
                if raw:
                    self._send_bytes(200, "image/jpeg", raw)
                else:
                    self._send_json(503, {"ok": False, "error": "bridge offline"})
                return

            if path == "/api/record/live.jpg":
                if MOCK_LIVE_FRONT.is_file():
                    self._send_bytes(200, "image/jpeg", MOCK_LIVE_FRONT.read_bytes())
                else:
                    raw = app.bridge.get_bytes("/cam/front.jpg")
                    if raw:
                        self._send_bytes(200, "image/jpeg", raw)
                    else:
                        self._send_json(404, {"ok": False, "error": "no live frame"})
                return

            if path == "/api/collections":
                self._send_json(200, {"ok": True, "collections": es.list_collections()})
                return

            if path.startswith("/api/collections/"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/collections/"):].split("/") if p]
                if any(p in ("..", ".") for p in parts):
                    self._send_json(404, {"ok": False, "error": "invalid path"})
                    return
                if len(parts) == 2 and parts[1] == "episodes":
                    res = es.list_episodes(parts[0])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return
                if len(parts) == 3 and parts[1] == "episodes":
                    res = es.get_episode_detail(parts[0], parts[2])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return
                if len(parts) == 5 and parts[1] == "episodes" and parts[3] == "preview" and parts[4] in ("start.jpg", "end.jpg"):
                    ep = es.resolve_episode_dir(parts[0], parts[2])
                    if not ep:
                        self._send_json(404, {"ok": False, "error": "episode not found"})
                        return
                    which = "start" if parts[4] == "start.jpg" else "end"
                    img = es.find_preview_image(ep, which)
                    if img:
                        self._send_bytes(200, img[1], img[0])
                    else:
                        self._send_json(404, {"ok": False, "error": "preview not available"})
                    return

            if path.startswith("/api/logs/"):
                slot = path[len("/api/logs/"):]
                if slot not in app.procs:
                    self._send_json(404, {"ok": False, "error": "unknown slot"})
                    return
                since = 0
                for kv in query.split("&"):
                    if kv.startswith("since="):
                        try:
                            since = int(kv.split("=", 1)[1])
                        except Exception:
                            pass
                self._send_json(200, app.procs[slot].logs_since(since))
                return

            if path == "/api/eval/overview":
                ov = scan_eval_overview()
                self._send_json(200, {
                    "ok": True,
                    **ov,
                    "eval_process": app.procs["eval"].status(),
                })
                return

            if path == "/api/eval/traces":
                qs = urllib.parse.parse_qs(query)
                rd = (qs.get("run_dir") or [""])[0]
                code, payload = read_eval_artifact(rd, "eval_traces.json")
                self._send_json(code, payload)
                return

            if path == "/api/eval/report":
                qs = urllib.parse.parse_qs(query)
                rd = (qs.get("run_dir") or [""])[0]
                code, payload = read_eval_artifact(rd, "eval_report.md")
                self._send_json(code, payload)
                return

            if path == "/api/eval/config":
                qs = urllib.parse.parse_qs(query)
                rd = (qs.get("run_dir") or [""])[0]
                code, payload = read_eval_artifact(rd, ".hydra/config.yaml")
                self._send_json(code, payload)
                return

            if path == "/api/eval/leaderboard":
                qs = urllib.parse.parse_qs(query)
                since = (qs.get("since") or [""])[0].strip()
                self._send_json(200, build_eval_leaderboard(since=since))
                return

            if path == "/api/behavior_graphs/status":
                viewer_st = app.procs["bg_viewer"].status()
                self._send_json(200, {
                    "ok": True,
                    **scan_behavior_graphs_status(check_viewer_health=bool(viewer_st.get("running"))),
                    "build_process": app.procs["bg_build"].status(),
                    "viewer_process": viewer_st,
                })
                return

            if path == "/api/rollouts/groups":
                self._send_json(200, {"ok": True, "groups": list_rollout_groups()})
                return

            if path.startswith("/api/rollouts/"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/rollouts/"):].split("/") if p]
                if any(p in ("..", ".") for p in parts):
                    self._send_json(404, {"ok": False, "error": "invalid path"})
                    return
                if len(parts) == 1:
                    res = list_rollouts_in_group(parts[0])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return
                if len(parts) == 2:
                    res = get_rollout_detail(parts[0], parts[1])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return

            if path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error": "unknown api route"})
                return

            # Static TSX dist serving
            if not WEB_DIST.is_dir():
                msg = (
                    "<h1>Workbench UI not built yet</h1>"
                    "<p>Run <code>bun install && bun run build</code> inside <code>ui/deploy/web</code>.</p>"
                ).encode("utf-8")
                self._send_bytes(503, "text/html; charset=utf-8", msg)
                return

            rel = urllib.parse.unquote(path.lstrip("/")) or "index.html"
            if ".." in rel.split("/"):
                self._send_json(403, {"ok": False})
                return
            target = (WEB_DIST / rel).resolve()
            if WEB_DIST.resolve() not in target.parents and target != WEB_DIST.resolve():
                self._send_json(403, {"ok": False})
                return
            if not target.is_file():
                target = WEB_DIST / "index.html"
            ctype, _ = mimetypes.guess_type(str(target))
            self._send_bytes(200, ctype or "application/octet-stream", target.read_bytes())

        def do_POST(self):
            try:
                self._do_post_inner()
            except Exception as e:
                self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

        def _do_post_inner(self):
            if not self._check_post_auth():
                return
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
                return

            if path == "/api/bridge/restart":
                app.procs["bridge"].stop(timeout_s=2.0)
                app.ensure_bridge()
                self._send_json(200, {"ok": True, "process": app.procs["bridge"].status()})
                return

            if path == "/api/policy/start":
                res = app.start_policy(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/policy/stop":
                st = app.procs["policy"].stop()
                self._send_json(200, {"ok": True, "process": st})
                return

            if path == "/api/logger/start":
                res = app.start_logger(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/logger/stop":
                st = app.procs["logger"].stop()
                self._send_json(200, {"ok": True, "process": st})
                return

            if path == "/api/gate/start":
                res = app.gate_start(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/gate/stop":
                res = app.gate_stop()
                self._send_json(200, res)
                return

            if path == "/api/gate/release":
                dur = float(body.get("duration_s", 1.2)) if isinstance(body, dict) else 1.2
                ok, res = app.bridge.post_json("/gate/release", {"duration_s": dur}, timeout=0.6)
                self._send_json(200 if ok else 503, {"ok": ok, **res})
                return

            if path == "/api/customer_cam/start":
                res = app.start_customer_cam()
                self._send_json(200 if res.get("ok") else 500, res)
                return

            if path == "/api/customer_cam/stop":
                res = app.stop_customer_cam()
                self._send_json(200 if res.get("ok") else 500, res)
                return

            if path == "/api/telemetry/reset":
                ok, res = app.bridge.post_json("/reset", {})
                self._send_json(200, {"ok": ok, **res})
                return

            if path == "/api/checkpoints/save":
                res = pin_checkpoint_preset(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path.startswith("/api/rollouts/") and path.endswith("/label"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/rollouts/"):-len("/label")].split("/") if p]
                if len(parts) == 2 and not any(p in ("..", ".") for p in parts):
                    res = save_rollout_label(parts[0], parts[1], body)
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

            if path.startswith("/api/rollouts/") and path.endswith("/discard"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/rollouts/"):-len("/discard")].split("/") if p]
                if len(parts) == 2 and not any(p in ("..", ".") for p in parts):
                    res = discard_rollout(parts[0], parts[1])
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

            if path == "/api/record/preset":
                preset = el.write_active_preset(body)
                derived = el.derive_slot_fields(
                    preset.get("boxhoehe"),
                    preset.get("bauteil"),
                    preset.get("position"),
                    preset.get("folienlage"),
                )
                self._send_json(200, {"ok": True, "preset": preset, "derived": derived})
                return

            if path == "/api/record/parts":
                name = str(body.get("name") or "").strip()
                if not name:
                    self._send_json(400, {"ok": False, "error": "Part name is required"})
                    return
                part = el.add_part(name)
                self._send_json(200, {"ok": True, "part": part, "vocabulary": es.condition_catalog_dict()})
                return

            if path == "/api/record/start":
                res = app.start_recorder(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/record/stop":
                st = app.procs["recorder"].stop()
                self._send_json(200, {"ok": True, "status": st})
                return

            if path == "/api/record/vive":
                MOCK_VIVE_FILE.write_text(str(time.time()), encoding="utf-8")
                self._send_json(200, {"ok": True})
                return

            if path == "/api/dagger/start":
                res = app.start_dagger(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/dagger/stop":
                st = app.procs["dagger"].stop()
                self._send_json(200, {"ok": True, "status": st})
                return

            if path == "/api/dagger/cmd":
                res = app.send_dagger_cmd(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/eval/run":
                res = app.start_eval(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/eval/stop":
                st = app.procs["eval"].stop()
                self._send_json(200, {"ok": True, "process": st})
                return

            if path == "/api/eval/archive":
                run_dir = str(body.get("run_dir") or "")
                archived = bool(body.get("archived", True))
                res = save_model_archive_state(run_dir, archived)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/behavior_graphs/build":
                res = app.start_bg_build(body)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/behavior_graphs/viewer/start":
                res = app.start_bg_viewer()
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/behavior_graphs/viewer/stop":
                st = app.procs["bg_viewer"].stop()
                self._send_json(200, {"ok": True, "process": st})
                return

            if path.startswith("/api/collections/") and path.endswith("/label"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/collections/"): -len("/label")].split("/") if p]
                if len(parts) == 3 and parts[1] == "episodes" and not any(p in ("..", ".") for p in parts):
                    res = es.save_episode_label(parts[0], parts[2], body)
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

            if path.startswith("/api/collections/") and path.endswith("/discard"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/collections/"): -len("/discard")].split("/") if p]
                if len(parts) == 3 and parts[1] == "episodes" and not any(p in ("..", ".") for p in parts):
                    res = es.discard_episode(parts[0], parts[2])
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Stage 3 & 4 Robotics Deployment & Labeling Workbench")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1 localhost only)")
    ap.add_argument("--port", type=int, default=8790, help="Workbench HTTP port (default: 8790)")
    ap.add_argument("--bridge-port", type=int, default=8791, help="Internal ROS 2 bridge port inside container (default: 8791)")
    ap.add_argument("--no-bridge", action="store_true", help="Do not auto-spawn workbench_ros_bridge.py")
    ap.add_argument("--mock", action="store_true", help="Auto-start looping Episode 275 mock stream on launch")
    ap.add_argument("--mock-episode", type=int, default=275, help="Episode index for --mock (default: 275)")
    ap.add_argument("--open-browser", action="store_true", help="Open Chrome --app window on startup")
    ap.add_argument("--allowed-hosts", default="", help="Comma-separated extra allowed Host/Origin hostnames")
    ap.add_argument("--mdns-host", default="", help="Optional .local mDNS hostname to publish via Avahi (e.g. operate.local)")
    ap.add_argument("--mdns-iface", default="", help="Network interface for mDNS publishing (e.g. enp5s0)")
    ap.add_argument("--mdns-ip", default="", help="Optional explicit IPv4 override for mDNS publishing")
    args = ap.parse_args()

    extra_hosts = [h.strip() for h in args.allowed_hosts.split(",") if h.strip()]
    if args.mdns_host.strip():
        mdns_h = args.mdns_host.strip().lower().rstrip(".")
        if not mdns_h.endswith(".local"):
            mdns_h = f"{mdns_h}.local"
        extra_hosts.append(mdns_h)
    if args.mdns_ip.strip():
        extra_hosts.append(args.mdns_ip.strip())

    if args.host not in ("127.0.0.1", "localhost"):
        os.environ.setdefault("BEHAVIOR_GRAPHS_HOST", "0.0.0.0")

    app = WorkbenchApp(bridge_port=args.bridge_port, bind_host=args.host, allowed_hosts=extra_hosts)
    app.mock_mode = bool(args.mock)
    if not args.no_bridge and not args.mock:
        app.ensure_bridge()

    if args.mock:
        app.start_dagger({"mode": "mock"})
        if not args.no_bridge:
            def _launch_mock_bridge():
                try:
                    app.ensure_bridge()
                except Exception:
                    return
                for _ in range(25):
                    h = app.bridge.get_json("/health", timeout=0.3)
                    if h and h.get("ok"):
                        app.start_policy({
                            "mode": "mock",
                            "episode": int(args.mock_episode),
                            "store": "demos",
                            "hz": 18.0,
                            "loop": True,
                            "progress_checkpoint": "/ros2_ws/data/training/models/progress_heads/prg_0008_mt_sqrt_inv/best_progress_head.pt",
                        })
                        break
                    time.sleep(0.2)
            threading.Thread(target=_launch_mock_bridge, daemon=True).start()

    handler_cls = make_handler(app)
    srv = None
    actual_port = args.port
    for candidate in range(args.port, args.port + 10):
        try:
            srv = _ReuseTCPServer((args.host, candidate), handler_cls)
            actual_port = candidate
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"Could not bind ports {args.port}..{args.port + 9}")

    mdns: Optional[AvahiAliasPublisher] = None
    if args.mdns_host.strip():
        mdns = AvahiAliasPublisher(
            hostname=args.mdns_host.strip(),
            port=actual_port,
            iface=args.mdns_iface.strip() or None,
            ip_override=args.mdns_ip.strip() or None,
            on_ip_change=app.add_allowed_host,
        )
        published_ip = mdns.start()
        if published_ip:
            app.add_allowed_host(published_ip)

    url = f"http://{mdns.hostname}:{actual_port}" if mdns is not None else f"http://{args.host}:{actual_port}"
    print(
        f"[Operate] Ready on {url} (bind={args.host}:{actual_port}, bridge port={args.bridge_port}, container={CONTAINER_NAME})",
        flush=True,
    )
    print(f"[Operate] App mode hint: google-chrome --app={url}", flush=True)

    if args.open_browser:
        try:
            subprocess.Popen(["google-chrome", f"--app={url}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def _sig_handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[Operate] Shutting down...", flush=True)
    finally:
        if mdns is not None:
            mdns.stop()
        srv.shutdown()
        app.shutdown()


if __name__ == "__main__":
    main()
