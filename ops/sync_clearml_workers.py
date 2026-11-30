#!/usr/bin/env python3
"""Synchronize ops/clearml_workers.yaml to all ClearML GPU workers (local + SSH).

Reads the central YAML file and ensures every reachable worker has:
  1. The exact `worker.d/gpu0.env` parameters (QUEUE, MIN_FREE_MB, MAX_UTIL,
     WINDOW, WEEKEND_ALWAYS, BUDGET_SEC).
  2. Its systemd user gate timer enabled/disabled according to `scheduler` and
     `enabled` (skipping timer activation if `nvidia-smi` fails on that host).
  3. Local `gpu-queue.service` stopped when `scheduler: clearml`, or started
     when `scheduler: legacy`.

Triggered automatically on file save via `prehensio-worker-sync.path` and every
5 minutes via `prehensio-worker-sync.timer`.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

DEFAULT_CFG = Path(__file__).resolve().parent / "clearml_workers.yaml"
SSH_OPTS = ["-o", "ConnectTimeout=5", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]


def ensure_ssh_agent() -> Dict[str, str]:
    env = os.environ.copy()
    try:
        rc = subprocess.run(["ssh-add", "-l"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except FileNotFoundError:
        rc = 1
    if rc != 0:
        gcr = f"/run/user/{os.getuid()}/gcr/ssh"
        if os.path.exists(gcr):
            env["SSH_AUTH_SOCK"] = gcr
    return env


def run_host(ssh_host: str, script: str, env: Dict[str, str], timeout: int = 15) -> Tuple[int, str, str]:
    if ssh_host == "LOCAL":
        cmd = ["bash", "-c", script]
    else:
        cmd = ["ssh", *SSH_OPTS, ssh_host, "bash", "-s"]
    try:
        p = subprocess.run(
            cmd,
            input=None if ssh_host == "LOCAL" else script,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:
        return 1, "", str(exc)


def render_gpu_env(name: str, w: Dict[str, Any]) -> str:
    worker_id = str(w.get("worker_id") or f"{name}:gpu0")
    lines = [
        f"WORKER_ID={worker_id}",
        f"QUEUE={w.get('queue', 'gpu_train')}",
        f"MIN_FREE_MB={int(w.get('min_free_mb', 10000))}",
        f"MAX_UTIL={int(w.get('max_util', 25))}",
        f"WINDOW={w.get('window', '18:00-05:00')}",
        f"WEEKEND_ALWAYS={1 if w.get('weekend_always', True) else 0}",
        f"BUDGET_SEC={int(w.get('budget_sec', 600))}",
    ]
    return "\n".join(lines) + "\n"


def sync_worker(name: str, w: Dict[str, Any], scheduler: str, env: Dict[str, str], dry_run: bool, status_only: bool) -> str:
    label = w.get("label", name)
    ssh_host = str(w["ssh_host"])
    wdir = str(w["worker_dir"])
    unit = str(w["unit_base"])
    want_active = (scheduler == "clearml") and bool(w.get("enabled", True))
    desired_env = render_gpu_env(name, w)

    if status_only:
        probe = f"""
t_act=$(systemctl --user is-active {shlex.quote(unit + '.timer')} 2>/dev/null || true); t_act=${{t_act:-missing}}
s_act=$(systemctl --user is-active {shlex.quote(unit + '.service')} 2>/dev/null || true); s_act=${{s_act:-missing}}
q=$(grep '^QUEUE=' {shlex.quote(wdir + '/worker.d/gpu0.env')} 2>/dev/null | cut -d= -f2 || echo '?')
win=$(grep '^WINDOW=' {shlex.quote(wdir + '/worker.d/gpu0.env')} 2>/dev/null | cut -d= -f2 || echo '?')
util=$(grep '^MAX_UTIL=' {shlex.quote(wdir + '/worker.d/gpu0.env')} 2>/dev/null | cut -d= -f2 || echo '?')
if nvidia-smi -L >/dev/null 2>&1; then
  gpu=$(nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader 2>/dev/null | head -n1)
else
  gpu='NO_DRIVER'
fi
echo "timer=$t_act service=$s_act queue=$q window=$win max_util=${{util}}% | $gpu"
"""
        rc, out, err = run_host(ssh_host, probe, env)
        state = out if rc == 0 and out else f"UNREACHABLE ({err or rc})"
        want_tag = "ON " if want_active else "OFF"
        return f"  {label:<32} [yaml:{want_tag}] {state}"

    env_path = f"{wdir}/worker.d/gpu0.env"
    if dry_run:
        return f"  {label:<32} DRY-RUN want_timer={'ON' if want_active else 'OFF'} window={w.get('window')} queue={w.get('queue')}"

    # Idempotent remote sync: only writes gpu0.env if changed, and enforces timer state
    desired_quoted = shlex.quote(desired_env)
    script = f"""
set -e
ENV_FILE={shlex.quote(env_path)}
UNIT={shlex.quote(unit)}
WANT_ACTIVE={'1' if want_active else '0'}
DESIRED={desired_quoted}

mkdir -p "$(dirname "$ENV_FILE")"
CUR=""
if [ -f "$ENV_FILE" ]; then
  CUR=$(cat "$ENV_FILE"; echo x)
  CUR=${{CUR%x}}
fi

CHANGED=0
if [ "$CUR" != "$DESIRED" ]; then
  printf '%s' "$DESIRED" > "$ENV_FILE"
  CHANGED=1
fi

T_ACT=$(systemctl --user is-active "${{UNIT}}.timer" 2>/dev/null || true)
T_EN=$(systemctl --user is-enabled "${{UNIT}}.timer" 2>/dev/null || true)
HAS_GPU=0
if nvidia-smi -L >/dev/null 2>&1; then
  HAS_GPU=1
fi

ACTION="unchanged"
if [ "$WANT_ACTIVE" = "1" ]; then
  if [ "$HAS_GPU" = "0" ]; then
    if [ "$T_ACT" = "active" ] || [ "$T_EN" = "enabled" ]; then
      systemctl --user disable --now "${{UNIT}}.timer" >/dev/null 2>&1 || true
    fi
    ACTION="waiting_for_nvidia_driver"
  elif [ "$T_ACT" != "active" ] || [ "$T_EN" != "enabled" ]; then
    systemctl --user daemon-reload
    systemctl --user enable --now "${{UNIT}}.timer" >/dev/null 2>&1
    ACTION="timer_enabled"
  fi
else
  if [ "$T_ACT" = "active" ] || [ "$T_EN" = "enabled" ]; then
    systemctl --user disable --now "${{UNIT}}.timer" >/dev/null 2>&1 || true
    ACTION="timer_disabled"
  fi
fi

echo "env=$([ $CHANGED -eq 1 ] && echo updated || echo ok) timer=$ACTION"
"""
    rc, out, err = run_host(ssh_host, script, env)
    if rc != 0:
        return f"  {label:<32} WARN unreachable/error ({err or rc})"
    return f"  {label:<32} {out}"


def sync_local_scheduler(scheduler: str, env: Dict[str, str], dry_run: bool, status_only: bool) -> None:
    units = ["gpu-queue.service", "gpu-queue-web.service", "prehensio-clearml-pull.timer", "prehensio-worker-sync.timer", "prehensio-worker-sync.path"]
    if status_only:
        print(f"=== Scheduler Mode: {scheduler.upper()} ({DEFAULT_CFG.name}) ===")
        for u in units:
            st = subprocess.run(["systemctl", "--user", "is-active", u], capture_output=True, text=True).stdout.strip() or "missing"
            en = subprocess.run(["systemctl", "--user", "is-enabled", u], capture_output=True, text=True).stdout.strip() or "missing"
            print(f"  {u:<34} active={st:<10} enabled={en}")
        return

    if dry_run:
        print(f"[sync] DRY-RUN local scheduler={scheduler}")
        return

    if scheduler == "clearml":
        subprocess.run(["systemctl", "--user", "disable", "--now", "gpu-queue.service", "gpu-queue-web.service"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["systemctl", "--user", "enable", "--now", "prehensio-clearml-pull.timer"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif scheduler == "legacy":
        subprocess.run(["systemctl", "--user", "enable", "--now", "gpu-queue.service", "gpu-queue-web.service"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CFG), help="Path to clearml_workers.yaml")
    p.add_argument("--dry-run", action="store_true", help="Show planned changes without applying")
    p.add_argument("--status", action="store_true", help="Print live status of scheduler and all workers")
    p.add_argument("--set-scheduler", choices=["clearml", "legacy"], default=None, help="Update scheduler mode in YAML before syncing")
    args = p.parse_args()

    cfg_path = Path(args.config)
    raw_text = cfg_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw_text) or {}

    if args.set_scheduler:
        # Preserve comments in YAML by doing a targeted line replacement
        new_lines = []
        replaced = False
        for line in raw_text.splitlines(keepends=True):
            if line.lstrip().startswith("scheduler:"):
                comment = ""
                if "#" in line:
                    comment = "  #" + line.split("#", 1)[1]
                else:
                    comment = "\n"
                new_lines.append(f"scheduler: {args.set_scheduler}{comment}")
                replaced = True
            else:
                new_lines.append(line)
        if not replaced:
            new_lines.insert(0, f"scheduler: {args.set_scheduler}\n")
        cfg_path.write_text("".join(new_lines), encoding="utf-8")
        doc["scheduler"] = args.set_scheduler

    scheduler = str(doc.get("scheduler", "clearml")).strip().lower()
    if scheduler not in ("clearml", "legacy"):
        print(f"[sync] ERROR invalid scheduler={scheduler!r} in {cfg_path}", file=sys.stderr)
        return 2

    env = ensure_ssh_agent()
    workers = doc.get("workers") or {}

    if args.status:
        sync_local_scheduler(scheduler, env, dry_run=False, status_only=True)
        print("\n=== ClearML GPU Gate Workers ===")
        for name, w in workers.items():
            print(sync_worker(name, w, scheduler, env, dry_run=False, status_only=True))
        return 0

    print(f"[sync] Applying {cfg_path.name} (scheduler={scheduler})...")
    if scheduler == "clearml":
        # Stop legacy first before enabling ClearML workers
        sync_local_scheduler(scheduler, env, dry_run=args.dry_run, status_only=False)
        for name, w in workers.items():
            print(sync_worker(name, w, scheduler, env, dry_run=args.dry_run, status_only=False))
    else:
        # Disable ClearML timers first before starting legacy gpu_queue
        for name, w in workers.items():
            print(sync_worker(name, w, scheduler, env, dry_run=args.dry_run, status_only=False))
        sync_local_scheduler(scheduler, env, dry_run=args.dry_run, status_only=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
