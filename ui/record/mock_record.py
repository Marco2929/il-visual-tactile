#!/usr/bin/env python3
"""Mock Vive-Tracker Recorder for testing & demonstrating ui/record/ without hardware.

Reads real front_rgb PNG frames from an existing episode under /mnt/data/data
(fallback: synthesizes clean labelled test JPEGs with PIL/numpy) and cycles or
steps through the exact same state machine as record.py:
    IDLE -> SETUP -> RECORDING -> CONFIRMING -> episode_XXX_success / _failed

Saves mock episodes ONLY under data/recording/episodes/_mock_demo/ so real
collections under /mnt/data/data are never modified.
"""

from __future__ import annotations

import argparse
import glob
import os
import pathlib
import random
import shutil
import signal
import sys
import time
import urllib.request

RECORD_UI_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = RECORD_UI_DIR.parents[1]
RECORD_UTILS_DIR = REPO_ROOT / "data" / "recording" / "record_utils"
if str(RECORD_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(RECORD_UTILS_DIR))

import episode_labels as el  # noqa: E402

MOCK_ROOT = REPO_ROOT / "data" / "recording" / "episodes" / "_mock_demo"
CTRL_FILE = REPO_ROOT / "data" / "recording" / ".mock_vive_trigger"
LIVE_FRAME_PATH = REPO_ROOT / "data" / "recording" / ".mock_live_front.jpg"

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def _discover_sample_frames() -> list[pathlib.Path]:
    for col in ("folien_mitte_a_saeule", "folien_oben_a_saeule", "folien_unten_a_sauele"):
        base = pathlib.Path("/mnt/data/data") / col
        if not base.is_dir():
            continue
        for ep in sorted(base.glob("episode_*_success")):
            fr = ep / "front_rgb"
            if fr.is_dir():
                imgs = sorted(fr.glob("*.png")) + sorted(fr.glob("*.jpg"))
                if len(imgs) >= 4:
                    return imgs
    return []


def _write_jpeg_from_source(src: pathlib.Path | None, dst: pathlib.Path, overlay: str = "") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    if HAS_PIL and src is not None and src.is_file():
        img = Image.open(src).convert("RGB")
        img.thumbnail((800, 450))
        if overlay:
            draw = ImageDraw.Draw(img)
            draw.rectangle([10, 10, 10 + max(240, len(overlay) * 7), 36], fill=(15, 23, 42))
            draw.text((18, 16), overlay, fill=(56, 189, 248))
        img.save(tmp, format="JPEG", quality=85)
        os.replace(tmp, dst)
        return
    if src is not None and src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return
    if HAS_PIL:
        img = Image.new("RGB", (640, 360), (22, 34, 59))
        draw = ImageDraw.Draw(img)
        draw.text((30, 160), overlay or "MOCK ZED FRONT CAMERA", fill=(226, 232, 240))
        img.save(tmp, format="JPEG", quality=85)
        os.replace(tmp, dst)


def _next_idx(root: pathlib.Path) -> int:
    used = []
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith("episode_"):
                parts = d.name.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    used.append(int(parts[1]))
    return max(used) + 1 if used else 0


class MockRecorder:
    def __init__(self, auto_cycle: bool = True):
        self.auto_cycle = auto_cycle
        self.running = True
        self.state = "IDLE"
        self.root_dir = MOCK_ROOT
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.ep_idx = _next_idx(self.root_dir)
        self.current_ep_dir: pathlib.Path | None = None
        self.pending_ep_dir: pathlib.Path | None = None
        self.pending_idx: int | None = None
        self.last_episode_dir: str | None = None
        self.last_episode_status: str | None = None
        self.frames = _discover_sample_frames()
        self.frame_cursor = 0
        self.rec_started_at = 0.0
        self.confirm_started_at = 0.0
        self.state_entered_at = time.time()

        if CTRL_FILE.exists():
            CTRL_FILE.unlink()

        print(f"[MockRecord] Saving mock episodes to: {self.root_dir}", flush=True)
        print(f"[MockRecord] Loaded {len(self.frames)} real sample ZED frames", flush=True)
        print("[MockRecord] Ready. Vive Button Workflow: IDLE -> SETUP -> RECORDING -> CONFIRMING -> SUCCESS", flush=True)
        self._publish_status()

    def _publish_status(self) -> None:
        el.write_recorder_status({
            "mode": "mock",
            "pid": os.getpid(),
            "state": self.state,
            "collection": "_mock_demo",
            "root_dir": str(self.root_dir),
            "episode_idx": self.ep_idx,
            "pending_episode": self.pending_ep_dir.name if self.pending_ep_dir else None,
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
            },
        })

    def _current_sample_frame(self) -> pathlib.Path | None:
        if not self.frames:
            return None
        return self.frames[self.frame_cursor % len(self.frames)]

    def handle_vive_press(self) -> None:
        now = time.time()
        if self.state == "IDLE":
            preset = el.read_active_preset()
            self.state = "SETUP"
            self.state_entered_at = now
            print(
                f"[SETUP] Teleop ACTIVE. Move to start pose "
                f"({preset.get('boxhoehe')}/{preset.get('bauteil')} {preset.get('position')} {preset.get('folienlage')})",
                flush=True,
            )
        elif self.state == "SETUP":
            preset = el.read_active_preset()
            ep_dir = self.root_dir / f"episode_{self.ep_idx:03d}"
            while any(pathlib.Path(str(ep_dir) + s).exists() for s in ("", "_success", "_failed")):
                self.ep_idx += 1
                ep_dir = self.root_dir / f"episode_{self.ep_idx:03d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            self.current_ep_dir = ep_dir
            self.frame_cursor = 0
            el.write_episode_labels(
                ep_dir,
                preset,
                collection="_mock_demo",
                episode_idx=self.ep_idx,
            )
            _write_jpeg_from_source(
                self._current_sample_frame(),
                ep_dir / el.PREVIEW_START,
                overlay=f"MOCK START ep_{self.ep_idx:03d} • {preset.get('boxhoehe')}/{preset.get('position')}/{preset.get('folienlage')}",
            )
            self.state = "RECORDING"
            self.rec_started_at = now
            self.state_entered_at = now
            print(f"[RECORDING] Episode {self.ep_idx} started -> {ep_dir.name}", flush=True)
        elif self.state == "RECORDING":
            if self.current_ep_dir is not None:
                last_src = self.frames[-1] if self.frames else None
                _write_jpeg_from_source(
                    last_src,
                    self.current_ep_dir / el.PREVIEW_END,
                    overlay=f"MOCK END ep_{self.ep_idx:03d}",
                )
            self.pending_ep_dir = self.current_ep_dir
            self.pending_idx = self.ep_idx
            self.current_ep_dir = None
            self.ep_idx += 1
            self.state = "CONFIRMING"
            self.confirm_started_at = now
            self.state_entered_at = now
            print(f"[STOPPED] Episode {self.pending_idx}. Press Vive within 2.5s for SUCCESS.", flush=True)
        elif self.state == "CONFIRMING":
            self._finalize("success")
        self._publish_status()

    def _finalize(self, suffix: str) -> None:
        if self.pending_ep_dir and self.pending_ep_dir.exists():
            final_dir = self.root_dir / f"episode_{self.pending_idx:03d}_{suffix}"
            os.rename(self.pending_ep_dir, final_dir)
            el.update_episode_labels(final_dir)
            self.last_episode_dir = str(final_dir)
            self.last_episode_status = suffix
            sym = "✅" if suffix == "success" else "❌"
            print(f"{sym} Episode {self.pending_idx} -> {suffix.upper()}", flush=True)
        self.pending_ep_dir = None
        self.pending_idx = None
        self.state = "IDLE"
        self.state_entered_at = time.time()
        self._publish_status()

    def step(self) -> None:
        now = time.time()
        if CTRL_FILE.is_file():
            try:
                CTRL_FILE.unlink()
            except Exception:
                pass
            self.handle_vive_press()

        # Advance live front frame preview periodically
        if self.frames:
            src = self._current_sample_frame()
            if self.state == "RECORDING":
                self.frame_cursor = (self.frame_cursor + max(1, len(self.frames) // 20)) % len(self.frames)
            _write_jpeg_from_source(src, LIVE_FRAME_PATH, overlay=f"MOCK ZED LIVE [{self.state}]")

        # Confirmation timeout
        if self.state == "CONFIRMING" and (now - self.confirm_started_at) >= 2.5:
            if self.auto_cycle and (self.pending_idx or 0) % 4 == 3:
                self._finalize("failed")
            elif self.auto_cycle:
                self._finalize("success")
            else:
                self._finalize("failed")

        # Auto-demo cadence (non-blocking) when --auto is enabled
        if self.auto_cycle:
            elapsed = now - self.state_entered_at
            if self.state == "IDLE" and elapsed >= 2.0:
                self.handle_vive_press()
            elif self.state == "SETUP" and elapsed >= 1.8:
                self.handle_vive_press()
            elif self.state == "RECORDING" and elapsed >= 3.5:
                self.handle_vive_press()
            elif self.state == "CONFIRMING" and elapsed >= 1.0 and ((self.pending_idx or 0) % 4 != 3):
                self.handle_vive_press()

        self._publish_status()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock Vive Recorder for Record Dashboard")
    ap.add_argument("--auto", action="store_true", help="Automatically cycle demo takes")
    args = ap.parse_args()

    rec = MockRecorder(auto_cycle=args.auto)

    def _sig(_s, _f):
        rec.running = False

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    try:
        while rec.running:
            rec.step()
            time.sleep(0.25)
    finally:
        if rec.state == "RECORDING":
            rec.handle_vive_press()
        if rec.state == "CONFIRMING":
            rec._finalize("failed")
        el.write_recorder_status({"mode": "mock", "state": "OFFLINE"})
        print("[MockRecord] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
