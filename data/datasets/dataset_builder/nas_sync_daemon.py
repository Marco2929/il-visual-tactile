#!/usr/bin/env python3
"""Host-side LeRobot NAS sync daemon (mirrors dev/recording/deploy/ingest_client.py).

Scans LEROBOT_DATASETS_DIR for valid LeRobot datasets (containing meta/info.json;
never touches zarr_datasets or hidden directories), tracks upload state in a JSONL
ledger, and atomically syncs new or updated datasets to DATASET_SERVER_ROOT on the
mounted NAS (/mnt/nas/execution/<hostname>/datasets/<name>).

Intended to run as root via a systemd timer (with --once):
    python3 nas_sync_daemon.py --config ../configs/dataset_server.env --once
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from uploader import is_cifs_mounted, load_server_env, resolve_push_config, upload_dataset  # noqa: E402


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Ledger:
    """Append-only JSONL state ledger (same pattern as dev/recording/deploy/ingest_common.py)."""

    def __init__(self, path: Path):
        self.path = path
        self.state: Dict[str, Dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    key = entry.get("key")
                    if key:
                        self.state[key] = entry
                except json.JSONDecodeError:
                    continue

    def get(self, key: str) -> Dict[str, Any]:
        return dict(self.state.get(key, {}))

    def put(self, key: str, **fields: Any) -> None:
        entry = self.get(key)
        entry["key"] = key
        entry["updated"] = now_iso()
        entry.update(fields)
        self.state[key] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")


def dataset_fingerprint(dataset_dir: Path) -> str:
    """Fast deterministic fingerprint from relative paths, sizes, and mtimes."""
    h = hashlib.sha256()
    for p in sorted(dataset_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(dataset_dir).as_posix()
        st = p.stat()
        h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8"))
    return h.hexdigest()


def discover_lerobot_datasets(base_dir: Path):
    """Yield valid LeRobot dataset directories (skip hidden dirs & anything without meta/info.json)."""
    if not base_dir.is_dir():
        return
    for entry in sorted(base_dir.iterdir()):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        if (entry / "meta" / "info.json").is_file():
            yield entry


def sync_once(env_path: Optional[Path] = None, dry_run: bool = False) -> int:
    env = load_server_env(env_path)
    cfg = resolve_push_config(True, env_path=env_path)

    datasets_dir = Path(
        os.environ.get("LEROBOT_DATASETS_DIR")
        or env.get("LEROBOT_DATASETS_DIR", str(HERE.parent / "lerobot_datasets"))
    )
    ledger_path = Path(
        os.environ.get("NAS_SYNC_LEDGER")
        or env.get("NAS_SYNC_LEDGER", "/var/lib/prehensio/nas_sync_ledger.jsonl")
    )
    max_attempts = int(
        os.environ.get("NAS_SYNC_MAX_ATTEMPTS")
        or env.get("NAS_SYNC_MAX_ATTEMPTS", "3")
    )

    # Single-instance lock (same pattern as ingest_server.py)
    lock_path = ledger_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = lock_path.open("w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"{now_iso()} another nas_sync_daemon instance is already running, skipping.", flush=True)
        return 0

    try:
        ledger = Ledger(ledger_path)
        datasets = list(discover_lerobot_datasets(datasets_dir))
        print(
            f"{now_iso()} scanning {datasets_dir} -> found {len(datasets)} LeRobot dataset(s); "
            f"target={cfg['server']}:{cfg['remote_root']}",
            flush=True,
        )

        if not dry_run and str(cfg.get("server", "local")).strip() in ("", "local"):
            target_root = Path(cfg["remote_root"])
            env_req = os.environ.get("DATASET_SERVER_REQUIRE_MOUNT")
            require_mount = (
                env_req.lower() in ("true", "1", "yes")
                if env_req is not None
                else str(target_root).startswith("/mnt/")
            )
            if require_mount:
                mount_target = target_root if target_root.is_mount() else target_root.parent
                if not is_cifs_mounted(mount_target):
                    print(
                        f"{now_iso()} NAS mount '{mount_target}' is not active (no CIFS/SMB3 mount); "
                        f"skipping sync without incrementing retry counters.",
                        flush=True,
                    )
                    return 1

        failures = 0
        for ds in datasets:
            key = ds.name
            fp = dataset_fingerprint(ds)
            prev = ledger.get(key)

            if prev.get("status") == "uploaded" and prev.get("fingerprint") == fp:
                continue

            if (
                prev.get("status") == "failed"
                and prev.get("fingerprint") == fp
                and prev.get("attempts", 0) >= max_attempts
            ):
                print(
                    f"{now_iso()} {key}: skipped (failed {prev.get('attempts')}/{max_attempts} for current fingerprint)",
                    flush=True,
                )
                continue

            if dry_run:
                print(f"{now_iso()} [dry-run] would upload {ds} -> {cfg['remote_root']}/datasets/{key}", flush=True)
                continue

            attempts = (prev.get("attempts", 0) if prev.get("fingerprint") == fp else 0) + 1
            ok = upload_dataset(ds, config=cfg, dataset_name=key)
            if ok:
                ledger.put(
                    key,
                    status="uploaded",
                    fingerprint=fp,
                    attempts=0,
                    source=str(ds),
                    target=f"{cfg['remote_root']}/datasets/{key}",
                )
                print(f"{now_iso()} {key}: uploaded", flush=True)
            else:
                failures += 1
                ledger.put(
                    key,
                    status="failed" if attempts >= max_attempts else "retry",
                    fingerprint=fp,
                    attempts=attempts,
                    source=str(ds),
                )
                print(f"{now_iso()} {key}: upload failed ({attempts}/{max_attempts})", flush=True)

        return 1 if failures else 0
    finally:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync local LeRobot datasets to mounted NAS.")
    parser.add_argument(
        "--config",
        type=Path,
        default=HERE.parent / "configs" / "dataset_server.env",
        help="Path to dataset_server.env",
    )
    parser.add_argument("--once", action="store_true", help="Run a single sync pass and exit")
    parser.add_argument("--dry-run", action="store_true", help="List datasets that would be uploaded")
    args = parser.parse_args()

    rc = sync_once(env_path=args.config, dry_run=args.dry_run)
    sys.exit(rc)


if __name__ == "__main__":
    main()
