#!/usr/bin/env python3
"""Hardware-free HG-DAgger & Rollout-Gate Mock Simulator for Unified Workbench.

Reuses real sample camera frames via `ui/record/mock_record.py`, simulates:
  - Rollout Gate approach (Arm -> P1..P5/height + Hand -> [0.0]*20)
  - Policy autonomous control (`cartesian_motion_controller`)
  - Vive Button 3 handover (`POLICY -> PAUSED`, `PAUSED <-> TELEOP` / `forward_position_controller`)
  - `Resume Policy` (`PAUSED -> POLICY`), `Finish Success/Failed` (`_dagger_success` / `_dagger_failed`), `Discard`
  - Live telemetry (`.mock_dagger_telemetry.json`), front+wrist mock JPEGs, and `.record_status.json`

Mock episodes are saved ONLY under `data/recording/episodes/_mock_demo/`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import signal
import sys
import time
from typing import Any, Dict, Optional

DEPLOY_UI_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DEPLOY_UI_DIR.parents[1]
RECORD_UI_DIR = REPO_ROOT / "ui" / "record"
RECORDING_DIR = REPO_ROOT / "data" / "recording"
RECORD_UTILS_DIR = RECORDING_DIR / "record_utils"

for p in (str(RECORD_UTILS_DIR), str(RECORD_UI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import episode_labels as el  # noqa: E402
import mock_record as mr  # noqa: E402

CMD_FILE = RECORDING_DIR / ".mock_dagger_cmd"
VIVE_FILE = mr.CTRL_FILE
LIVE_FRONT_PATH = mr.LIVE_FRAME_PATH
LIVE_WRIST_PATH = RECORDING_DIR / ".mock_live_wrist.jpg"
TELEMETRY_PATH = RECORDING_DIR / ".mock_dagger_telemetry.json"

CONTROLLERS = {
    "policy": "cartesian_motion_controller",
    "teleop": "forward_position_controller",
}


class MockDaggerRunner:
    def __init__(self):
        self.running = True
        self.state = "IDLE"
        self.root_dir = mr.MOCK_ROOT
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.ep_idx = mr._next_idx(self.root_dir)
        self.current_ep_dir: Optional[pathlib.Path] = None
        self.last_episode_dir: Optional[str] = None
        self.last_episode_status: Optional[str] = None

        self.active_controller = CONTROLLERS["policy"]
        self.gate_status = "idle"
        self.gate_detail = ""
        self.pause_reason = ""
        self.interventions = 0
        self.frames_by_mode = {"policy": 0, "paused": 0, "teleop": 0}

        self._approach_target_pos = "P1"
        self._approach_target_height = "mitte"
        self._approach_auto_start = False
        self._approach_started_at = 0.0
        self._approach_duration_s = 1.2
        self._tick_idx = 0

        self.frames = mr._discover_sample_frames()
        self.frame_cursor = 0
        for p in (CMD_FILE, VIVE_FILE):
            if p.exists():
                p.unlink()

        print(f"[MockDAgger] Output root: {self.root_dir} ({len(self.frames)} sample frames)", flush=True)
        self._write_live_frames()
        self._publish_status()

    def _write_live_frames(self) -> None:
        src = self.frames[self.frame_cursor % len(self.frames)] if self.frames else None
        preset = el.read_active_preset()
        cond = f"{preset.get('boxhoehe', '-')}/{preset.get('bauteil', '-')} {preset.get('position', '-')} {preset.get('folienlage', '-')}"
        overlay = (
            f"MOCK HG-DAGGER | {self.state} | {self.active_controller} | "
            f"int={self.interventions} | {cond}"
        )
        mr._write_jpeg_from_source(src, LIVE_FRONT_PATH, overlay)
        wrist_overlay = f"MOCK WRIST | hand_0={'OPEN' if self.state != 'POLICY' else 'POLICY'} | {self.gate_status}"
        mr._write_jpeg_from_source(src, LIVE_WRIST_PATH, wrist_overlay)

        # Synthetic progress + EE Z telemetry for live charts in Unified UI
        t = self._tick_idx * 0.1
        active = self.state in ("POLICY", "TELEOP")
        prog = min(0.95, max(0.05, 0.15 + 0.018 * (self.frames_by_mode["policy"] + self.frames_by_mode["teleop"]))) if self.state != "IDLE" else 0.0
        z_ee = 0.23 - 0.14 * prog + (0.008 * math.sin(t * 2.0) if active else 0.0)
        sid = 0 if prog < 0.35 else (1 if prog < 0.7 else 2)
        snames = ("APPROACH", "PINCH_CONTACT", "LIFT_SUCCESS", "MISS_OR_LOST")
        el.atomic_write_json(TELEMETRY_PATH, {
            "t": time.time(),
            "state": self.state,
            "gate_status": self.gate_status,
            "gate_detail": self.gate_detail,
            "progress": round(prog, 3),
            "state_id": sid,
            "state_name": snames[sid],
            "ee_z": round(z_ee, 4),
            "hand_open_zero": self.state == "APPROACHING" or self.gate_status == "ready",
        })

    def _publish_status(self) -> None:
        el.write_recorder_status({
            "mode": "mock_hg_dagger",
            "pid": os.getpid(),
            "state": self.state,
            "collection": "_mock_demo",
            "root_dir": str(self.root_dir),
            "episode_idx": self.ep_idx,
            "active_episode": self.current_ep_dir.name if self.current_ep_dir else None,
            "active_controller": self.active_controller,
            "transition_busy": False,
            "gate_status": self.gate_status,
            "gate_detail": self.gate_detail,
            "pause_reason": self.pause_reason,
            "interventions": self.interventions,
            "frames_by_mode": dict(self.frames_by_mode),
            "last_episode_dir": self.last_episode_dir,
            "last_episode_status": self.last_episode_status,
            "preset": el.read_active_preset(),
            "checks": {
                "arm_ready": True,
                "wrist_live": True,
                "ft_live": True,
                "hand_joints_live": True,
                "hand_action_live": True,
                "arm_action_live": True,
                "policy_arm_action_live": True,
            },
        })

    def _begin_episode_policy(self) -> None:
        self.ep_idx = mr._next_idx(self.root_dir)
        ep_dir = self.root_dir / f"episode_{self.ep_idx:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        self.current_ep_dir = ep_dir
        self.interventions = 0
        self.frames_by_mode = {"policy": 0, "paused": 0, "teleop": 0}
        self.pause_reason = ""
        self.active_controller = CONTROLLERS["policy"]
        self.gate_status = "active"
        self.gate_detail = f"{self._approach_target_pos}:{self._approach_target_height}"

        preset = el.read_active_preset()
        labels = el.write_episode_labels(
            ep_dir, preset, collection="_mock_demo", episode_idx=self.ep_idx
        )
        labels["recording_mode"] = "hg_dagger"
        el.atomic_write_json(ep_dir / "labels.json", labels)

        src = self.frames[self.frame_cursor % len(self.frames)] if self.frames else None
        mr._write_jpeg_from_source(src, ep_dir / el.PREVIEW_START, f"START EP {self.ep_idx:03d} | {self._approach_target_pos}")
        self.state = "POLICY"
        print(f"[MockDAgger] POLICY started -> {ep_dir.name}", flush=True)

    def _finish_episode(self, suffix: str) -> None:
        if self.current_ep_dir is None or not self.current_ep_dir.is_dir():
            self.state = "IDLE"
            self.active_controller = CONTROLLERS["policy"]
            self.gate_status = "idle"
            return
        ep_dir = self.current_ep_dir
        self.current_ep_dir = None

        src = self.frames[(self.frame_cursor + 2) % len(self.frames)] if self.frames else None
        mr._write_jpeg_from_source(src, ep_dir / el.PREVIEW_END, f"END EP {self.ep_idx:03d} | {suffix}")
        el.atomic_write_json(ep_dir / "dagger_meta.json", {
            "recording_mode": "hg_dagger",
            "interventions": self.interventions,
            "frames_by_mode": dict(self.frames_by_mode),
            "last_pause_reason": self.pause_reason,
            "mock": True,
        })

        final_dir = self.root_dir / f"episode_{self.ep_idx:03d}_{suffix}"
        ep_dir.rename(final_dir)
        el.update_episode_labels(final_dir)
        self.last_episode_dir = str(final_dir)
        self.last_episode_status = "success" if suffix.endswith("_success") else "failed"
        self.ep_idx += 1
        self.state = "IDLE"
        self.active_controller = CONTROLLERS["policy"]
        self.gate_status = "idle"
        self.gate_detail = ""
        print(f"[MockDAgger] Saved {final_dir.name} (interventions={self.interventions})", flush=True)

    def _discard_episode(self) -> None:
        if self.current_ep_dir and self.current_ep_dir.is_dir():
            shutil.rmtree(self.current_ep_dir, ignore_errors=True)
            print(f"[MockDAgger] Discarded episode {self.ep_idx:03d}", flush=True)
        self.current_ep_dir = None
        self.state = "IDLE"
        self.active_controller = CONTROLLERS["policy"]
        self.gate_status = "idle"
        self.gate_detail = ""

    def handle_vive(self) -> None:
        if self.state == "POLICY":
            self.state = "PAUSED"
            self.pause_reason = "vive_button"
            self.gate_status = "inactive"
            print("[MockDAgger] Vive Button 3 -> PAUSED", flush=True)
        elif self.state == "PAUSED":
            self.active_controller = CONTROLLERS["teleop"]
            self.interventions += 1
            self.state = "TELEOP"
            print(f"[MockDAgger] Vive Button 3 -> TELEOP (Intervention #{self.interventions})", flush=True)
        elif self.state == "TELEOP":
            self.state = "PAUSED"
            self.pause_reason = "vive_button"
            print("[MockDAgger] Vive Button 3 -> PAUSED", flush=True)

    def handle_cmd(self, payload: Dict[str, Any]) -> None:
        cmd = str(payload.get("cmd") or "").strip().lower()
        pos = str(payload.get("position") or self._approach_target_pos or "P1").upper()
        height = str(payload.get("height") or self._approach_target_height or "mitte").lower()

        if cmd in ("goto", "approach_and_start"):
            if self.state != "IDLE":
                return
            self._approach_target_pos = pos
            self._approach_target_height = height
            self._approach_auto_start = (cmd == "approach_and_start")
            self._approach_started_at = time.time()
            self.active_controller = CONTROLLERS["policy"]
            self.gate_status = "moving"
            self.gate_detail = f"{pos}:{height} (Hand->0.0)"
            self.state = "APPROACHING"
            print(f"[MockDAgger] Approaching {pos}/{height} + opening hand to 0.0...", flush=True)
        elif cmd == "start":
            if self.state == "IDLE":
                self._approach_target_pos = pos
                self._approach_target_height = height
                self._begin_episode_policy()
        elif cmd == "pause":
            if self.state in ("POLICY", "TELEOP"):
                self.state = "PAUSED"
                self.pause_reason = "cmd_pause"
                self.gate_status = "inactive"
        elif cmd == "teleop":
            if self.state == "PAUSED":
                self.active_controller = CONTROLLERS["teleop"]
                self.interventions += 1
                self.state = "TELEOP"
        elif cmd == "resume":
            if self.state == "PAUSED":
                self.active_controller = CONTROLLERS["policy"]
                self.state = "POLICY"
                self.gate_status = "active"
                print("[MockDAgger] Resume POLICY", flush=True)
        elif cmd == "finish_success":
            if self.state in ("POLICY", "PAUSED", "TELEOP"):
                self._finish_episode("dagger_success")
        elif cmd == "finish_failed":
            if self.state in ("POLICY", "PAUSED", "TELEOP"):
                self._finish_episode("dagger_failed")
        elif cmd == "discard":
            if self.state != "IDLE":
                self._discard_episode()
        elif cmd == "stop":
            if self.state == "APPROACHING":
                self.state = "IDLE"
                self.gate_status = "inactive"
            elif self.state in ("POLICY", "TELEOP"):
                self.state = "PAUSED"
                self.pause_reason = "stop"
                self.gate_status = "inactive"

    def step(self) -> None:
        self._tick_idx += 1
        if VIVE_FILE.is_file():
            try:
                VIVE_FILE.unlink()
            except Exception:
                pass
            self.handle_vive()
        if CMD_FILE.is_file():
            try:
                raw = CMD_FILE.read_text(encoding="utf-8")
                CMD_FILE.unlink()
                payload = json.loads(raw) if raw.strip().startswith("{") else {"cmd": raw.strip()}
                self.handle_cmd(payload)
            except Exception:
                pass

        if self.state == "APPROACHING":
            elapsed = time.time() - self._approach_started_at
            if elapsed >= self._approach_duration_s:
                if self._approach_auto_start:
                    self._begin_episode_policy()
                else:
                    self.state = "IDLE"
                    self.gate_status = "ready"
                    self.gate_detail = f"{self._approach_target_pos}:{self._approach_target_height}"
                    print(f"[MockDAgger] Ready at {self.gate_detail} (hand 0.0)", flush=True)

        if self.state == "POLICY":
            self.frames_by_mode["policy"] += 1
            self.frame_cursor += 1
        elif self.state == "PAUSED":
            self.frames_by_mode["paused"] += 1
        elif self.state == "TELEOP":
            self.frames_by_mode["teleop"] += 1
            self.frame_cursor += 1

        self._write_live_frames()
        self._publish_status()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock HG-DAgger simulator")
    ap.parse_args()
    runner = MockDaggerRunner()

    def _sig(signum, frame):
        runner.running = False

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while runner.running:
            runner.step()
            time.sleep(0.15)
    finally:
        if runner.current_ep_dir and runner.current_ep_dir.is_dir():
            shutil.rmtree(runner.current_ep_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
