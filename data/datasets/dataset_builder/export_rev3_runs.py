#!/usr/bin/env python3
"""Export episodes from a multi-episode LeRobot v3.0 dataset into Tobi's Rev-3 NAS schema.

Spec: "Data server: recording schema, catalog and viewer" (rev 3, 30 Nov 2026).

Layout produced under <output_root>:
  .recordings-root
  <cell_id>/
    <YYYY-MM-DD>_<HHMMSS>_<cell_id>/
      config.yaml
      run_end.json
      run_manifest.json
      episodes/
        ep_0001/
          episode.json
          snapshot/static_cam.png
          lerobot/                  # standalone LeRobot v3.0 dataset (total_episodes == 1)
          logs/source_meta.json     # original per-episode prehensio_labels
          manifest.json

Usage:
  /home/mm/venvs/lerobot/bin/python export_rev3_runs.py \
      --source /home/mm/dev/il-visual-tactile/data/datasets/lerobot_datasets/foil_lifting_box_progress \
      --output /tmp/prehensio_rev3_export \
      --max-per-collection 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SCHEMA_VERSION = "1.0.0"
ID_RE = re.compile(r"^[a-z0-9-]+$")
EP_DIR_RE = re.compile(r"^ep_(\d{4,})$")

DEFAULT_COLLECTIONS = [
    ("folien_oben_a_saeule", "foil-a-saeule"),
    ("folien_oben_b_saeule", "foil-b-saeule"),
    ("folien_oben_heckleuchte", "foil-heckleuchte"),
]


def utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Naive datetime: {ts}")
    return dt.astimezone(timezone.utc)


def make_run_id(cell_id: str, started_at: datetime) -> str:
    dt = started_at.astimezone(timezone.utc)
    return f"{dt.strftime('%Y-%m-%d_%H%M%S')}_{cell_id}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


class _QuotedStr(str):
    """Force PyYAML to emit a double-quoted string (required for ISO-8601 timestamps in 5.2)."""


def _quoted_representer(dumper: yaml.SafeDumper, data: _QuotedStr) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style='"')


class _ConfigDumper(yaml.SafeDumper):
    pass


_ConfigDumper.add_representer(_QuotedStr, _quoted_representer)


def dump_config_yaml(cfg: dict[str, Any], path: Path) -> None:
    to_dump = dict(cfg)
    to_dump["started_at"] = _QuotedStr(to_dump["started_at"])
    to_dump["schema_version"] = _QuotedStr(to_dump["schema_version"])
    text = yaml.dump(to_dump, Dumper=_ConfigDumper, sort_keys=False, allow_unicode=True)
    write_text_atomic(path, text)


def git_sha(repo_dir: Path) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return r.stdout.strip() or "unknown"


def transcode_episode_video(
    src_mp4: Path,
    dst_mp4: Path,
    from_ts: float,
    to_ts: float,
    fps: int,
    expected_frames: int,
) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = dst_mp4.with_name(f".{dst_mp4.name}.tmp.mp4")
    duration = max(0.05, to_ts - from_ts)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{from_ts:.6f}",
        "-i",
        str(src_mp4),
        "-t",
        f"{duration:.6f}",
        "-frames:v",
        str(expected_frames),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-an",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_mp4, dst_mp4)


def extract_snapshot(src_mp4: Path, dst_png: Path) -> None:
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = dst_png.with_name(f".{dst_png.name}.tmp.png")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_mp4),
        "-frames:v",
        "1",
        str(tmp_png),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_png, dst_png)


def rename_camera_key(key: str, src_cam: str, dst_cam: str) -> str:
    return key.replace(src_cam, dst_cam) if src_cam in key else key


def write_manifest(directory: Path, kind: str, run_id: str, episode_index: int | None) -> dict[str, Any]:
    if kind == "episode":
        rel_files = sorted(
            p.relative_to(directory).as_posix()
            for p in directory.rglob("*")
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(directory).parts)
            and p.name != "manifest.json"
        )
        manifest_path = directory / "manifest.json"
    elif kind == "run":
        rel_files = []
        for name in ("config.yaml", "run_end.json"):
            if (directory / name).is_file():
                rel_files.append(name)
        eval_dir = directory / "evaluation"
        if eval_dir.is_dir():
            rel_files.extend(
                sorted(
                    p.relative_to(directory).as_posix()
                    for p in eval_dir.rglob("*")
                    if p.is_file() and not any(part.startswith(".") for part in p.relative_to(directory).parts)
                )
            )
        rel_files.sort()
        manifest_path = directory / "run_manifest.json"
    else:
        raise ValueError(f"Unknown manifest kind: {kind}")

    entries = []
    for rel in rel_files:
        p = directory / rel
        entries.append(
            {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "episode_index": episode_index,
        "created_at": utc_iso(datetime.now(timezone.utc)),
        "files": entries,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def export_single_episode_lerobot(
    src_ds: Path,
    dst_lerobot: Path,
    src_ep_idx: int,
    ep_row_table: pa.Table,
    full_data_table: pa.Table,
    src_info: dict[str, Any],
    src_stats: dict[str, Any],
    src_cam: str = "observation.images.front",
    dst_cam: str = "observation.images.static",
) -> tuple[int, Path]:
    """Slice one episode from src_ds into a standalone LeRobot v3.0 dataset at dst_lerobot."""
    row = ep_row_table.to_pylist()[0]
    from_idx = int(row["dataset_from_index"])
    to_idx = int(row["dataset_to_index"])
    length = int(row["length"])
    fps = int(src_info["fps"])
    assert to_idx - from_idx == length, f"Length mismatch: {to_idx - from_idx} != {length}"

    # 1. Slice data parquet & reset episode_index / index / frame_index / timestamp
    ep_data = full_data_table.slice(from_idx, length)
    cols: dict[str, pa.Array] = {}
    for name in ep_data.schema.names:
        if name == "episode_index":
            cols[name] = pa.array(np.zeros(length, dtype=np.int64), type=pa.int64())
        elif name == "index":
            cols[name] = pa.array(np.arange(length, dtype=np.int64), type=pa.int64())
        elif name == "frame_index":
            cols[name] = pa.array(np.arange(length, dtype=np.int64), type=pa.int64())
        elif name == "timestamp":
            cols[name] = pa.array(np.arange(length, dtype=np.float32) / np.float32(fps), type=pa.float32())
        else:
            cols[name] = ep_data[name]
    out_data = pa.table(cols, schema=ep_data.schema)
    data_out_path = dst_lerobot / "data" / "chunk-000" / "file-000.parquet"
    data_out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_data, data_out_path)

    # 2. Transcode both camera slices to H.264
    cam_pairs = [
        (src_cam, dst_cam),
        ("observation.images.wrist", "observation.images.wrist"),
    ]
    static_mp4_path: Path | None = None
    for orig_cam, new_cam in cam_pairs:
        c_idx = int(row[f"videos/{orig_cam}/chunk_index"])
        f_idx = int(row[f"videos/{orig_cam}/file_index"])
        t0 = float(row[f"videos/{orig_cam}/from_timestamp"])
        t1 = float(row[f"videos/{orig_cam}/to_timestamp"])
        src_mp4 = src_ds / "videos" / orig_cam / f"chunk-{c_idx:03d}" / f"file-{f_idx:03d}.mp4"
        dst_mp4 = dst_lerobot / "videos" / new_cam / "chunk-000" / "file-000.mp4"
        transcode_episode_video(src_mp4, dst_mp4, t0, t1, fps, length)
        if new_cam == dst_cam:
            static_mp4_path = dst_mp4

    assert static_mp4_path is not None

    # 3. Build single-episode meta/episodes/chunk-000/file-000.parquet
    new_ep_cols: list[pa.Array] = []
    new_ep_fields: list[pa.Field] = []
    ep_duration = length / float(fps)
    for field in ep_row_table.schema:
        old_name = field.name
        new_name = rename_camera_key(old_name, src_cam, dst_cam)
        if old_name == "episode_index":
            arr = pa.array([0], type=pa.int64())
        elif old_name in ("data/chunk_index", "data/file_index", "meta/episodes/chunk_index", "meta/episodes/file_index"):
            arr = pa.array([0], type=pa.int64())
        elif old_name == "dataset_from_index":
            arr = pa.array([0], type=pa.int64())
        elif old_name == "dataset_to_index":
            arr = pa.array([length], type=pa.int64())
        elif old_name.endswith("/chunk_index") or old_name.endswith("/file_index"):
            arr = pa.array([0], type=pa.int64())
        elif old_name.endswith("/from_timestamp"):
            arr = pa.array([0.0], type=pa.float64())
        elif old_name.endswith("/to_timestamp"):
            arr = pa.array([ep_duration], type=pa.float64())
        elif old_name in ("stats/episode_index/min", "stats/episode_index/max"):
            arr = pa.array([[0]], type=field.type)
        elif old_name in ("stats/episode_index/mean", "stats/episode_index/std",
                          "stats/episode_index/q01", "stats/episode_index/q10",
                          "stats/episode_index/q50", "stats/episode_index/q90",
                          "stats/episode_index/q99"):
            arr = pa.array([[0.0]], type=field.type)
        elif old_name == "stats/index/min":
            arr = pa.array([[0]], type=field.type)
        elif old_name == "stats/index/max":
            arr = pa.array([[length - 1]], type=field.type)
        else:
            arr = ep_row_table[old_name]
        new_ep_fields.append(pa.field(new_name, field.type, nullable=field.nullable))
        new_ep_cols.append(arr)

    out_ep_table = pa.table(new_ep_cols, schema=pa.schema(new_ep_fields, metadata=ep_row_table.schema.metadata))
    ep_meta_path = dst_lerobot / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    ep_meta_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_ep_table, ep_meta_path)

    # 4. Copy meta/tasks.parquet
    shutil.copy2(src_ds / "meta" / "tasks.parquet", dst_lerobot / "meta" / "tasks.parquet")

    # 5. Write meta/stats.json (extract per-episode stats from episode row, with front->static renamed)
    ep_stats: dict[str, dict[str, Any]] = {}
    for k, v in row.items():
        if not k.startswith("stats/"):
            continue
        parts = k.split("/")
        feat = rename_camera_key(parts[1], src_cam, dst_cam)
        stat_name = parts[2]
        val = v
        if feat == "episode_index":
            val = [0] if stat_name in ("min", "max") else ([length] if stat_name == "count" else [0.0])
        elif feat == "index" and stat_name == "min":
            val = [0]
        elif feat == "index" and stat_name == "max":
            val = [length - 1]
        ep_stats.setdefault(feat, {})[stat_name] = val
    write_json_atomic(dst_lerobot / "meta" / "stats.json", ep_stats)

    # 6. Write meta/info.json (total_episodes == 1, front -> static, video.codec == h264)
    out_info = json.loads(json.dumps(src_info))
    out_info["total_episodes"] = 1
    out_info["total_frames"] = length
    out_info["splits"] = {"train": "0:1"}
    new_features: dict[str, Any] = {}
    for fk, fv in out_info["features"].items():
        new_fk = rename_camera_key(fk, src_cam, dst_cam)
        fv_copy = json.loads(json.dumps(fv))
        if fv_copy.get("dtype") == "video" and isinstance(fv_copy.get("info"), dict):
            fv_copy["info"]["video.codec"] = "h264"
            fv_copy["info"]["video.pix_fmt"] = "yuv420p"
            fv_copy["info"]["video.fps"] = fps
        new_features[new_fk] = fv_copy
    out_info["features"] = new_features
    write_json_atomic(dst_lerobot / "meta" / "info.json", out_info)

    return length, static_mp4_path


def validate_export(root: Path) -> None:
    """Strict local self-check against Tobi's Rev-3 spec (sections 3, 4, 5.2-5.5, 5.7)."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    assert (root / ".recordings-root").is_file(), "Missing .recordings-root sentinel"
    run_dirs = sorted(
        p for p in root.glob("*/*")
        if p.is_dir() and not p.parent.name.startswith((".", "_", "#"))
    )
    assert run_dirs, "No runs exported"

    seen_run_ids: set[str] = set()
    for run_dir in run_dirs:
        cell_folder = run_dir.parent.name
        run_folder = run_dir.name
        assert ID_RE.match(cell_folder), f"Invalid cell_id folder: {cell_folder}"

        # Load config.yaml via SafeLoader; started_at MUST remain a str (quoted ISO-8601)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        assert isinstance(cfg["started_at"], str), f"started_at in config.yaml not quoted string: {type(cfg['started_at'])}"
        started_dt = parse_utc(cfg["started_at"])
        expected_run_id = make_run_id(cfg["cell_id"], started_dt)
        assert cfg["cell_id"] == cell_folder, f"cell_mismatch: {cfg['cell_id']} vs {cell_folder}"
        assert cfg["run_id"] == run_folder == expected_run_id, f"run_id_mismatch: {cfg['run_id']} vs {run_folder} vs {expected_run_id}"
        assert cfg["run_id"] not in seen_run_ids, f"duplicate_run_id: {cfg['run_id']}"
        seen_run_ids.add(cfg["run_id"])
        assert ID_RE.match(cfg["part_id"]), f"Invalid part_id: {cfg['part_id']}"
        assert cfg["workflow"] in ("bt", "yaml_il")
        assert "converter" in cfg["software"] and cfg["software"]["converter"]
        allowed_cfg_keys = {
            "schema_version", "run_id", "cell_id", "robot_type", "hand_type",
            "workflow", "instruction", "part_id", "is_evaluation", "customer",
            "software", "started_at", "params", "notes",
        }
        extra = set(cfg) - allowed_cfg_keys
        assert not extra, f"Forbidden extra keys in config.yaml: {extra}"

        # Validate run_end.json
        run_end = json.loads((run_dir / "run_end.json").read_text(encoding="utf-8"))
        assert run_end["run_id"] == cfg["run_id"]
        assert run_end["end_reason"] in ("completed", "stopped", "error")
        parse_utc(run_end["ended_at"])

        # Validate run_manifest.json
        rm = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        assert rm["run_id"] == cfg["run_id"] and rm["episode_index"] is None
        for entry in rm["files"]:
            rel = entry["path"]
            assert not rel.startswith("/") and ".." not in Path(rel).parts
            p = run_dir / rel
            assert p.is_file(), f"Missing file in run_manifest: {rel}"
            assert p.stat().st_size == entry["size_bytes"]
            assert sha256_file(p) == entry["sha256"]

        # Validate episodes
        ep_dirs = sorted(p for p in (run_dir / "episodes").iterdir() if p.is_dir())
        assert len(ep_dirs) == run_end["episode_count"]
        for i, ep_dir in enumerate(ep_dirs, start=1):
            m = EP_DIR_RE.match(ep_dir.name)
            assert m and int(m.group(1)) == i, f"Bad episode folder {ep_dir.name} (expected ep_{i:04d})"

            ep = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
            allowed_ep_keys = {
                "schema_version", "run_id", "episode_index", "started_at", "ended_at",
                "outcome", "stages", "compute_ms", "label", "error",
            }
            assert not (set(ep) - allowed_ep_keys), f"Extra keys in episode.json: {set(ep) - allowed_ep_keys}"
            assert ep["run_id"] == cfg["run_id"]
            assert ep["episode_index"] == i
            s_dt = parse_utc(ep["started_at"])
            e_dt = parse_utc(ep["ended_at"])
            assert e_dt >= s_dt
            assert ep["outcome"] == "success" and ep["stages"] == []
            assert isinstance(ep["compute_ms"], (int, float))

            # Validate LeRobot metadata
            info = json.loads((ep_dir / "lerobot" / "meta" / "info.json").read_text(encoding="utf-8"))
            assert info["codebase_version"] == "v3.0"
            assert info["total_episodes"] == 1
            assert info["fps"] == 20
            assert "observation.images.static" in info["features"]
            assert "observation.images.wrist" in info["features"]
            assert "observation.images.front" not in info["features"]

            # Load via official LeRobotDatasetMetadata
            meta = LeRobotDatasetMetadata(f"prehensio/{run_folder}_ep{i:04d}", root=ep_dir / "lerobot")
            assert meta.total_episodes == 1
            assert meta.total_frames == info["total_frames"]

            # Verify ffprobe H.264 on both videos
            for cam in ("observation.images.static", "observation.images.wrist"):
                mp4 = ep_dir / "lerobot" / "videos" / cam / "chunk-000" / "file-000.mp4"
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", str(mp4)],
                    capture_output=True, text=True, check=True,
                ).stdout.strip()
                assert probe == "h264,yuv420p", f"Unexpected video format on {mp4}: {probe}"

            # Validate episode manifest.json
            em = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
            assert em["run_id"] == cfg["run_id"] and em["episode_index"] == i
            listed = {e["path"] for e in em["files"]}
            actual = {
                p.relative_to(ep_dir).as_posix()
                for p in ep_dir.rglob("*")
                if p.is_file() and p.name != "manifest.json"
            }
            assert listed == actual, f"Manifest file set mismatch in {ep_dir}: diff={listed ^ actual}"
            for entry in em["files"]:
                rel = entry["path"]
                assert not rel.startswith("/") and ".." not in Path(rel).parts
                p = ep_dir / rel
                assert p.stat().st_size == entry["size_bytes"]
                assert sha256_file(p) == entry["sha256"]

        print(f"VALIDATED RUN: {cell_folder}/{run_folder} ({len(ep_dirs)} episodes, part={cfg['part_id']})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LeRobot v3 episodes into Prehensio Rev-3 NAS schema.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("/home/mm/dev/il-visual-tactile/data/datasets/lerobot_datasets/foil_lifting_box_progress"),
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/prehensio_rev3_export"))
    parser.add_argument("--max-per-collection", type=int, default=5)
    parser.add_argument("--cell-id", default="bosch")
    parser.add_argument("--robot-type", default="ur10e")
    parser.add_argument("--hand-type", default="dg5f-right")
    args = parser.parse_args()

    src_ds = args.source.resolve()
    out_root = args.output.resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out_root / ".recordings-root", "prehensio-recordings-root\n")

    src_info = json.loads((src_ds / "meta" / "info.json").read_text(encoding="utf-8"))
    src_stats = json.loads((src_ds / "meta" / "stats.json").read_text(encoding="utf-8"))
    ep_table = pq.read_table(src_ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    data_table = pq.read_table(src_ds / "data" / "chunk-000" / "file-000.parquet")
    fps = int(src_info["fps"])
    repo_root = Path(__file__).resolve().parents[3]
    conv_sha = git_sha(repo_root)

    # Index prehensio episode metas by collection
    meta_dir = src_ds / "meta" / "prehensio"
    by_collection: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for p in sorted(meta_dir.glob("episode_*.json")):
        idx = int(p.stem.split("_")[1])
        d = json.loads(p.read_text(encoding="utf-8"))
        coll = (d.get("prehensio_labels") or {}).get("collection")
        if coll:
            by_collection.setdefault(coll, []).append((idx, d))

    for coll_name, part_id in DEFAULT_COLLECTIONS:
        entries = by_collection.get(coll_name, [])
        entries.sort(key=lambda item: (item[1].get("prehensio_labels") or {}).get("recorded_at", ""))
        selected = entries[: args.max_per_collection]
        assert selected, f"No episodes found for collection {coll_name}"

        run_started_dt = parse_utc(selected[0][1]["prehensio_labels"]["recorded_at"])
        run_id = make_run_id(args.cell_id, run_started_dt)
        run_dir = out_root / args.cell_id / run_id
        (run_dir / "episodes").mkdir(parents=True, exist_ok=True)

        instruction = selected[0][1].get("task", "Pinch the foil and lift it")
        box_height = (selected[0][1].get("prehensio_labels") or {}).get("box_height", "unknown")

        cfg = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "cell_id": args.cell_id,
            "robot_type": args.robot_type,
            "hand_type": args.hand_type,
            "workflow": "yaml_il",
            "instruction": instruction,
            "part_id": part_id,
            "is_evaluation": False,
            "software": {
                "converter": f"il-visual-tactile@{conv_sha}",
                "exporter": "export_rev3_runs.py",
            },
            "started_at": utc_iso(run_started_dt),
            "params": {
                "source_dataset": src_ds.name,
                "collection": coll_name,
                "box_height": box_height,
                "fps": fps,
                "source_pc": selected[0][1].get("pc", "monty5-pc"),
            },
            "notes": f"Example yaml_il run from {src_ds.name} (collection={coll_name}, box_height={box_height})",
        }
        dump_config_yaml(cfg, run_dir / "config.yaml")

        last_ended_dt = run_started_dt
        for out_ep_idx, (src_ep_idx, ep_meta) in enumerate(selected, start=1):
            ep_dir = run_dir / "episodes" / f"ep_{out_ep_idx:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)

            ep_row_table = ep_table.slice(src_ep_idx, 1)
            length, static_mp4 = export_single_episode_lerobot(
                src_ds=src_ds,
                dst_lerobot=ep_dir / "lerobot",
                src_ep_idx=src_ep_idx,
                ep_row_table=ep_row_table,
                full_data_table=data_table,
                src_info=src_info,
                src_stats=src_stats,
            )

            extract_snapshot(static_mp4, ep_dir / "snapshot" / "static_cam.png")
            write_json_atomic(ep_dir / "logs" / "source_meta.json", ep_meta)

            ep_started = parse_utc(ep_meta["prehensio_labels"]["recorded_at"])
            ep_ended = ep_started + timedelta(seconds=length / float(fps))
            if ep_ended > last_ended_dt:
                last_ended_dt = ep_ended

            ep_summary = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "episode_index": out_ep_idx,
                "started_at": utc_iso(ep_started),
                "ended_at": utc_iso(ep_ended),
                "outcome": ep_meta.get("outcome", "success"),
                "stages": [],
                "compute_ms": 0.0,
                "label": None,
                "error": None,
            }
            write_json_atomic(ep_dir / "episode.json", ep_summary)
            write_manifest(ep_dir, kind="episode", run_id=run_id, episode_index=out_ep_idx)

        run_end = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "ended_at": utc_iso(last_ended_dt),
            "episode_count": len(selected),
            "end_reason": "completed",
            "notes": f"Exported {len(selected)} episodes from {coll_name}",
        }
        write_json_atomic(run_dir / "run_end.json", run_end)
        write_manifest(run_dir, kind="run", run_id=run_id, episode_index=None)
        print(f"EXPORTED: {run_dir} ({len(selected)} episodes)")

    print("\n=== RUNNING STRICT REV-3 VALIDATION ===")
    validate_export(out_root)
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
