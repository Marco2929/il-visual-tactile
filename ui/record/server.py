#!/usr/bin/env python3
"""Host Supervisor & API Server for the Standalone Record Dashboard (`ui/record/`).

Runs on http://127.0.0.1:8792 (localhost only + CSRF session token):
  - Serves the built React/TSX UI (`ui/record/web/dist`)
  - Manages active recording preset (`data/recording/.record_preset.json`) read by
    `record.py` on Vive Tracker triggers without terminal `plan/` prompts
  - Reads live state (`data/recording/.record_status.json`) and optionally starts/stops
    `record.py` in `ros2_dev` or `mock_record.py` on host
  - Scans collections under `/mnt/data/data` and `data/recording/episodes/`
  - Serves First + Last Front-Camera previews (`preview_start.jpg` / `preview_end.jpg`,
    `front_rgb/` fallback, or lazy ZED `.svo2` extraction inside `ros2_dev`)
  - Updates `labels.json` + `_success`/`_failed` directory status synchronously
"""

from __future__ import annotations

import argparse
import collections
import http.server
import io
import json
import mimetypes
import os
import pathlib
import re
import secrets
import shlex
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any, Dict, List, Optional

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
WEB_DIST = THIS_DIR / "web" / "dist"
RECORDING_DIR = REPO_ROOT / "data" / "recording"
RECORD_UTILS_DIR = RECORDING_DIR / "record_utils"

if str(RECORD_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(RECORD_UTILS_DIR))

import episode_labels as el  # noqa: E402
import episode_store as es  # noqa: E402

list_collections = es.list_collections
list_episodes = es.list_episodes
get_episode_detail = es.get_episode_detail
_resolve_episode_dir = es.resolve_episode_dir
_find_preview_image = es.find_preview_image
save_episode_label = es.save_episode_label

EXTERNAL_HOST_ROOT = es.EXTERNAL_HOST_ROOT
LOCAL_EPISODES_ROOT = es.LOCAL_EPISODES_ROOT
CONTAINER_NAME = es.CONTAINER_NAME
MOCK_SCRIPT = THIS_DIR / "mock_record.py"
MOCK_CTRL_FILE = RECORDING_DIR / ".mock_vive_trigger"
MOCK_LIVE_FRAME = RECORDING_DIR / ".mock_live_front.jpg"


def sh_q(s: str) -> str:
    return shlex.quote(str(s))


class ManagedRecorderProcess:
    def __init__(self, max_lines: int = 600):
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.mode: Optional[str] = None  # "hardware" | "mock"
        self.logs: collections.deque = collections.deque(maxlen=max_lines)
        self.seq = 0
        self.pid_file = f"/tmp/rec_dash_{os.getuid()}.pid"

    def _append_log(self, line: str) -> None:
        with self.lock:
            self.seq += 1
            self.logs.append({"id": self.seq, "t": round(time.time(), 2), "line": line.rstrip("\r\n")})

    def is_running(self) -> bool:
        with self.lock:
            if self.proc is None:
                return False
            if self.proc.poll() is not None:
                return False
            return True

    def start(self, mode: str, collection: str, mock_auto: bool = True) -> Dict[str, Any]:
        if self.is_running():
            self.stop()

        if mode == "mock":
            cmd = ["/usr/bin/python3", "-u", str(MOCK_SCRIPT)]
            if mock_auto:
                cmd.append("--auto")
            self._append_log("[RecordDashboard] Starting mock recorder...")
        elif mode == "hardware":
            wrapped = (
                f"source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; "
                f"[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash >/dev/null 2>&1; "
                f"cd /ros2_ws/data/recording/record_utils; "
                f"export RECORD_FOLLOW_PRESET=1 FOLDER_NAME={sh_q(collection)}; "
                f"echo $$ > {self.pid_file}; "
                f"exec /usr/bin/python3 -u record.py"
            )
            cmd = ["docker", "exec", "-i", CONTAINER_NAME, "bash", "-c", wrapped]
            self._append_log(f"[RecordDashboard] Starting hardware record.py (collection={collection})...")
        else:
            return {"ok": False, "error": f"Unknown recorder mode: {mode}"}

        with self.lock:
            self.logs.clear()
            self.mode = mode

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
                for ln in proc.stdout:
                    self._append_log(ln)
            except Exception:
                pass
            rc = proc.wait()
            self._append_log(f"[RecordDashboard] Recorder exited (rc={rc})")

        threading.Thread(target=_pump, daemon=True).start()
        return {"ok": True, "status": self.status()}

    def stop(self) -> Dict[str, Any]:
        with self.lock:
            proc = self.proc
            mode = self.mode
        if proc is None:
            return self.status()
        try:
            if mode == "hardware":
                subprocess.run(
                    [
                        "docker", "exec", CONTAINER_NAME, "bash", "-c",
                        f"if [ -f {self.pid_file} ]; then P=$(cat {self.pid_file}); kill -INT $P 2>/dev/null || true; rm -f {self.pid_file}; fi",
                    ],
                    timeout=3.0,
                    check=False,
                    capture_output=True,
                )
            else:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.is_running(),
            "mode": self.mode,
            "seq": self.seq,
        }

    def logs_since(self, since: int) -> Dict[str, Any]:
        with self.lock:
            lines = [x for x in self.logs if x["id"] > since]
            return {"seq": self.seq, "lines": lines}


class RecordApp:
    def __init__(self):
        self.session_token = secrets.token_urlsafe(24)
        self.proc = ManagedRecorderProcess()

    def shutdown(self) -> None:
        self.proc.stop()


class _ReuseTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(app: RecordApp):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_bytes(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except BrokenPipeError:
                pass

        def _send_json(self, code: int, obj: Any):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, "application/json; charset=utf-8", raw)

        def _is_localhost_req(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0].lower()
            if host not in ("127.0.0.1", "localhost", ""):
                return False
            origin = self.headers.get("Origin")
            if origin:
                p = urllib.parse.urlparse(origin)
                if (p.hostname or "").lower() not in ("127.0.0.1", "localhost"):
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
                    self._send_json(403, {"ok": False, "error": "Localhost only"})
                    return
                self._send_json(200, {"ok": True, "token": app.session_token})
                return

            if path == "/api/config":
                all_parts = el.read_all_parts()
                self._send_json(200, {
                    "ok": True,
                    "preset": el.read_active_preset(),
                    "vocabulary": {
                        "boxhoehe": [{"code": k, "short": el.BOXHOEHEN[k]["code"], "label": el.BOXHOEHEN[k]["label"]} for k in el.HOEHEN_ORDER],
                        "bauteil": [{"code": k, "short": m["code"], "label": m["label"]} for k, m in all_parts.items()],
                        "position": [{"code": k, "label": el.POSITIONEN[k]} for k in el.POSITION_ORDER],
                        "folienlage": [{"code": k, "label": el.FOLIENLAGEN[k]} for k in el.LAGEN_ORDER],
                    },
                    "collections": list_collections(),
                })
                return

            if path == "/api/state":
                rec = el.read_recorder_status()
                last_ep = None
                if rec.get("last_episode_dir"):
                    lp = pathlib.Path(str(rec["last_episode_dir"]))
                    col_name = lp.parent.name
                    last_ep = {
                        "collection": col_name,
                        "episode": lp.name,
                        "status": el.status_of(lp),
                        "has_start": (lp / el.PREVIEW_START).is_file() or (lp / "front_rgb").is_dir(),
                        "has_end": (lp / el.PREVIEW_END).is_file() or (lp / "front_rgb").is_dir(),
                    }
                self._send_json(200, {
                    "ok": True,
                    "preset": el.read_active_preset(),
                    "recorder": rec,
                    "proc": app.proc.status(),
                    "last_episode": last_ep,
                })
                return

            if path == "/api/live/front.jpg":
                if MOCK_LIVE_FRAME.is_file():
                    self._send_bytes(200, "image/jpeg", MOCK_LIVE_FRAME.read_bytes())
                else:
                    self._send_json(404, {"ok": False, "error": "no live mock frame"})
                return

            if path == "/api/logs":
                since = 0
                for kv in query.split("&"):
                    if kv.startswith("since="):
                        try:
                            since = int(kv.split("=", 1)[1])
                        except Exception:
                            pass
                self._send_json(200, app.proc.logs_since(since))
                return

            if path == "/api/collections":
                self._send_json(200, {"ok": True, "collections": list_collections()})
                return

            if path.startswith("/api/collections/"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/collections/"):].split("/") if p]
                if any(p in ("..", ".") for p in parts):
                    self._send_json(404, {"ok": False, "error": "invalid path"})
                    return
                if len(parts) == 2 and parts[1] == "episodes":
                    res = list_episodes(parts[0])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return
                if len(parts) == 3 and parts[1] == "episodes":
                    res = get_episode_detail(parts[0], parts[2])
                    self._send_json(200 if res.get("ok") else 404, res)
                    return
                if len(parts) == 5 and parts[1] == "episodes" and parts[3] == "preview" and parts[4] in ("start.jpg", "end.jpg"):
                    ep = _resolve_episode_dir(parts[0], parts[2])
                    if not ep:
                        self._send_json(404, {"ok": False, "error": "episode not found"})
                        return
                    which = "start" if parts[4] == "start.jpg" else "end"
                    img = _find_preview_image(ep, which)
                    if img:
                        self._send_bytes(200, img[1], img[0])
                    else:
                        self._send_json(404, {"ok": False, "error": "preview not available"})
                    return

            if path.startswith("/api/"):
                self._send_json(404, {"ok": False, "error": "unknown route"})
                return

            if not WEB_DIST.is_dir():
                msg = (
                    "<h1>Record Dashboard UI not built yet</h1>"
                    "<p>Run <code>bun install && bun run build</code> inside <code>ui/record/web</code>.</p>"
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

            if path == "/api/preset":
                preset = el.write_active_preset(body)
                derived = el.derive_slot_fields(
                    preset.get("boxhoehe"),
                    preset.get("bauteil"),
                    preset.get("position"),
                    preset.get("folienlage"),
                )
                self._send_json(200, {"ok": True, "preset": preset, "derived": derived})
                return

            if path == "/api/parts":
                name = str(body.get("name") or "").strip()
                if not name:
                    self._send_json(400, {"ok": False, "error": "Part name is required"})
                    return
                part = el.add_part(name)
                all_parts = el.read_all_parts()
                self._send_json(200, {
                    "ok": True,
                    "part": part,
                    "bauteil": [{"code": k, "short": m["code"], "label": m["label"]} for k, m in all_parts.items()],
                })
                return

            if path == "/api/recorder/start":
                mode = str(body.get("mode") or "hardware")
                col = str(body.get("collection") or el.read_active_preset().get("collection") or "test_collection")
                auto = bool(body.get("auto", True))
                res = app.proc.start(mode, col, mock_auto=auto)
                self._send_json(200 if res.get("ok") else 400, res)
                return

            if path == "/api/recorder/stop":
                st = app.proc.stop()
                self._send_json(200, {"ok": True, "status": st})
                return

            if path == "/api/mock/vive_press":
                MOCK_CTRL_FILE.write_text(str(time.time()), encoding="utf-8")
                self._send_json(200, {"ok": True})
                return

            if path.startswith("/api/collections/") and path.endswith("/label"):
                parts = [urllib.parse.unquote(p) for p in path[len("/api/collections/"): -len("/label")].split("/") if p]
                if len(parts) == 3 and parts[1] == "episodes" and not any(p in ("..", ".") for p in parts):
                    res = save_episode_label(parts[0], parts[2], body)
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

            self._send_json(404, {"ok": False, "error": "unknown endpoint"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Record Dashboard HTTP Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--mock", action="store_true", help="Auto-start Mock Vive Recorder on launch")
    ap.add_argument("--no-auto", action="store_true", help="In --mock mode, wait for manual Vive press clicks instead of auto-cycling")
    ap.add_argument("--open-browser", action="store_true")
    args = ap.parse_args()

    app = RecordApp()
    if args.mock:
        app.proc.start("mock", "_mock_demo", mock_auto=not args.no_auto)

    handler_cls = make_handler(app)
    srv = None
    actual_port = args.port
    for cand in range(args.port, args.port + 10):
        try:
            srv = _ReuseTCPServer((args.host, cand), handler_cls)
            actual_port = cand
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f"Could not bind ports {args.port}..{args.port + 9}")

    url = f"http://{args.host}:{actual_port}"
    print(f"[RecordDashboard] Ready on {url} (mock={args.mock})", flush=True)

    if args.open_browser:
        try:
            subprocess.Popen(["google-chrome", f"--app={url}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def _sig(_s, _f):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[RecordDashboard] Shutting down cleanly...", flush=True)
        app.shutdown()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
