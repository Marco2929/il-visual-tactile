#!/usr/bin/env python3
"""Shared episode label & preset store for record.py, mock_record.py, and ui/record.

Keeps labels.json 100% compatible with data/datasets/dataset_builder/metadata/labels.py
without any rigid terminal plan/cursor loop.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_STORE_LOCK = threading.Lock()

RECORD_UTILS_DIR = pathlib.Path(__file__).resolve().parent
RECORDING_DIR = RECORD_UTILS_DIR.parent
PRESET_PATH = RECORDING_DIR / ".record_preset.json"
STATUS_PATH = RECORDING_DIR / ".record_status.json"
PARTS_PATH = RECORDING_DIR / ".record_parts.json"

SCHEMA_VERSION = 4

BOXHOEHEN: Dict[str, Dict[str, str]] = {
    "mitte": {"code": "HM", "label": "middle box height"},
    "oben": {"code": "HO", "label": "upper box height"},
    "unten": {"code": "HU", "label": "lower box height"},
}
HOEHEN_ORDER = ["mitte", "oben", "unten"]

BAUTEILE: Dict[str, Dict[str, str]] = {
    "a_saeule": {"code": "AS", "label": "A-Säule"},
    "b_saeule": {"code": "BS", "label": "B-Säule"},
    "heckleuchte": {"code": "HL", "label": "Heckleuchte"},
}
BAUTEIL_ORDER = ["a_saeule", "b_saeule", "heckleuchte"]

POSITIONEN: Dict[str, str] = {
    "P1": "center",
    "P2": "front left",
    "P3": "front right",
    "P4": "rear left",
    "P5": "rear right",
}
POSITION_ORDER = ["P1", "P2", "P3", "P4", "P5"]

FOLIENLAGEN: Dict[str, str] = {
    "L1": "top foil layer",
    "L2": "middle foil layer",
    "L3": "bottom foil layer",
}
LAGEN_ORDER = ["L1", "L2", "L3"]

PREVIEW_START = "preview_start.jpg"
PREVIEW_END = "preview_end.jpg"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(path: pathlib.Path | str, payload: Dict[str, Any]) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_json(path: pathlib.Path | str, default: Any = None) -> Any:
    p = pathlib.Path(path)
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def status_of(ep_dir: pathlib.Path | str) -> str:
    name = pathlib.Path(ep_dir).name
    if name.endswith("_success"):
        return "success"
    if name.endswith("_failed"):
        return "failed"
    return "open"


def _slugify_part(name: str) -> str:
    s = name.strip().lower()
    for src, dst in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        s = s.replace(src, dst)
    out = []
    prev_us = False
    for ch in s:
        if ch.isalnum():
            out.append(ch)
            prev_us = False
        elif not prev_us and out:
            out.append("_")
            prev_us = True
    return "".join(out).strip("_") or "custom_part"


def _part_short_code(label: str, existing_shorts: set[str]) -> str:
    words = [w for w in "".join(c if c.isalnum() else " " for c in label).split() if w]
    if len(words) >= 2:
        base = (words[0][0] + words[1][0]).upper()
    elif words:
        base = words[0][:2].upper()
    else:
        base = "PT"
    cand = base
    n = 2
    while cand in existing_shorts:
        cand = f"{base}{n}"
        n += 1
    return cand


def read_all_parts() -> Dict[str, Dict[str, str]]:
    """Return built-in German dataset parts plus any user-added custom parts."""
    merged: Dict[str, Dict[str, str]] = {k: dict(v) for k, v in BAUTEILE.items()}
    raw = read_json(PARTS_PATH, [])
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or "").strip()
            label = str(item.get("label") or "").strip()
            short = str(item.get("short") or "").strip()
            if code and label:
                merged[code] = {"code": short or code[:2].upper(), "label": label}
    return merged


def add_part(name: str) -> Dict[str, str]:
    """Persist a new custom part name so it remains selectable across runs."""
    label = str(name or "").strip()
    if not label:
        raise ValueError("Part name cannot be empty")
    with _STORE_LOCK:
        all_parts = read_all_parts()
        for code, meta in all_parts.items():
            if meta["label"].lower() == label.lower() or code == label.lower():
                return {"code": code, "short": meta["code"], "label": meta["label"]}
        slug = _slugify_part(label)
        if slug in all_parts:
            return {"code": slug, "short": all_parts[slug]["code"], "label": all_parts[slug]["label"]}
        short = _part_short_code(label, {m["code"] for m in all_parts.values()})
        custom_list = read_json(PARTS_PATH, [])
        if not isinstance(custom_list, list):
            custom_list = []
        entry = {"code": slug, "short": short, "label": label}
        custom_list.append(entry)
        tmp = PARTS_PATH.with_name(f".{PARTS_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(custom_list, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, PARTS_PATH)
        return entry


def derive_slot_fields(
    boxhoehe: Optional[str],
    bauteil: Optional[str],
    position: Optional[str],
    folienlage: Optional[str],
) -> Dict[str, Any]:
    """Compute canonical condition fields + deterministic slot/code when complete."""
    all_parts = read_all_parts()
    bh = boxhoehe if boxhoehe in BOXHOEHEN else None
    bt = bauteil if bauteil in all_parts else None
    pos = position if position in POSITIONEN else None
    lage = folienlage if folienlage in FOLIENLAGEN else None

    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "boxhoehe": bh,
        "boxhoehe_label": BOXHOEHEN[bh]["label"] if bh else None,
        "bauteil": bt,
        "bauteil_label": all_parts[bt]["label"] if bt else None,
        "position": pos,
        "position_label": POSITIONEN[pos] if pos else None,
        "folienlage": lage,
        "folienlage_label": FOLIENLAGEN[lage] if lage else None,
        "scene": f"{bh}/{bt}" if (bh and bt) else None,
    }

    if bh and bt in BAUTEILE:
        scene_idx = HOEHEN_ORDER.index(bh) * len(BAUTEIL_ORDER) + BAUTEIL_ORDER.index(bt)
        out["block"] = scene_idx + 1
    else:
        scene_idx = None
        out["block"] = None

    if scene_idx is not None and pos and lage:
        slot = (
            scene_idx * len(POSITION_ORDER) * len(LAGEN_ORDER)
            + POSITION_ORDER.index(pos) * len(LAGEN_ORDER)
            + LAGEN_ORDER.index(lage)
        )
        out["slot"] = slot
        out["slot_no"] = slot + 1
        out["in_plan"] = True
        out["code"] = f"{BOXHOEHEN[bh]['code']}-{all_parts[bt]['code']}-{pos}-{lage}_s{slot + 1:03d}"
    else:
        out["slot"] = None
        out["slot_no"] = None
        out["in_plan"] = False
        if bh and bt and pos and lage:
            out["code"] = f"{BOXHOEHEN[bh]['code']}-{all_parts[bt]['code']}-{pos}-{lage}"
        else:
            out["code"] = None
    return out


DEFAULT_PRESET: Dict[str, Any] = {
    "collection": "folien_mitte_a_saeule",
    "boxhoehe": "mitte",
    "bauteil": "a_saeule",
    "position": "P1",
    "folienlage": "L1",
    "notes": "",
}


def read_active_preset() -> Dict[str, Any]:
    raw = read_json(PRESET_PATH, {})
    if not isinstance(raw, dict):
        raw = {}
    merged = {**DEFAULT_PRESET, **{k: v for k, v in raw.items() if v is not None}}
    return merged


def write_active_preset(patch: Dict[str, Any]) -> Dict[str, Any]:
    with _STORE_LOCK:
        cur = read_active_preset()
        for k in ("collection", "boxhoehe", "bauteil", "position", "folienlage", "notes"):
            if k in patch:
                val = patch[k]
                if k == "collection":
                    cleaned = str(val or "").strip().replace("/", "_").replace("..", "")
                    if cleaned:
                        cur["collection"] = cleaned
                elif k == "notes":
                    cur["notes"] = str(val or "").strip()
                elif k == "boxhoehe":
                    cur["boxhoehe"] = val if val in BOXHOEHEN else None
                elif k == "bauteil":
                    cur["bauteil"] = val if val in read_all_parts() else None
                elif k == "position":
                    cur["position"] = val if val in POSITIONEN else None
                elif k == "folienlage":
                    cur["folienlage"] = val if val in FOLIENLAGEN else None
        cur["updated_at"] = now_iso()
        atomic_write_json(PRESET_PATH, cur)
        return cur


def write_episode_labels(
    episode_dir: pathlib.Path | str,
    preset: Dict[str, Any],
    *,
    collection: Optional[str] = None,
    episode_idx: Optional[int] = None,
) -> Dict[str, Any]:
    ep_path = pathlib.Path(episode_dir)
    derived = derive_slot_fields(
        preset.get("boxhoehe"),
        preset.get("bauteil"),
        preset.get("position"),
        preset.get("folienlage"),
    )
    payload: Dict[str, Any] = {
        **derived,
        "collection": collection or preset.get("collection") or ep_path.parent.name,
        "episode_dir": ep_path.name,
        "episode_idx": episode_idx,
        "episode_status": status_of(ep_path),
        "notes": str(preset.get("notes") or "").strip(),
        "recorded_at": now_iso(),
    }
    atomic_write_json(ep_path / "labels.json", payload)
    return payload


def update_episode_labels(
    episode_dir: pathlib.Path | str,
    *,
    boxhoehe: Any = ...,
    bauteil: Any = ...,
    position: Any = ...,
    folienlage: Any = ...,
    notes: Any = ...,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    """Update condition fields and/or rename episode directory cleanly."""
    ep_path = pathlib.Path(episode_dir).resolve()
    if status in ("success", "failed", "open"):
        cur_name = ep_path.name
        base_name = cur_name
        for suf in ("_success", "_failed"):
            if base_name.endswith(suf):
                base_name = base_name[: -len(suf)]
                break
        target_name = base_name if status == "open" else f"{base_name}_{status}"
        if target_name != cur_name:
            target_path = ep_path.parent / target_name
            if target_path.exists():
                raise FileExistsError(f"Target episode directory already exists: {target_path}")
            os.rename(ep_path, target_path)
            ep_path = target_path

    cur = read_json(ep_path / "labels.json", {}) or {}
    if not isinstance(cur, dict):
        cur = {}

    next_bh = cur.get("boxhoehe") if boxhoehe is ... else boxhoehe
    next_bt = cur.get("bauteil") if bauteil is ... else bauteil
    next_pos = cur.get("position") if position is ... else position
    next_lage = cur.get("folienlage") if folienlage is ... else folienlage
    next_notes = cur.get("notes", "") if notes is ... else str(notes or "").strip()

    derived = derive_slot_fields(next_bh, next_bt, next_pos, next_lage)
    cur.update(derived)
    cur["collection"] = cur.get("collection") or ep_path.parent.name
    cur["episode_dir"] = ep_path.name
    cur["episode_status"] = status_of(ep_path)
    cur["notes"] = next_notes
    if not cur.get("recorded_at"):
        cur["recorded_at"] = now_iso()
    cur["updated_at"] = now_iso()
    atomic_write_json(ep_path / "labels.json", cur)
    return {"episode_dir": str(ep_path), "labels": cur}


def write_recorder_status(payload: Dict[str, Any]) -> None:
    data = {**payload, "updated_at": now_iso()}
    try:
        atomic_write_json(STATUS_PATH, data)
    except Exception:
        pass


def read_recorder_status(stale_after_s: float = 5.0) -> Dict[str, Any]:
    raw = read_json(STATUS_PATH, None)
    if not isinstance(raw, dict):
        return {"online": False, "state": "OFFLINE"}
    ts = raw.get("updated_at")
    online = False
    if ts:
        try:
            dt = datetime.fromisoformat(str(ts))
            age = (datetime.now(timezone.utc) - dt).total_seconds()
            online = age <= stale_after_s
        except Exception:
            pass
    if not online:
        return {**raw, "online": False, "state": "OFFLINE"}
    return {**raw, "online": True}


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Episode labels update helper")
    ap.add_argument("--update-dir", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    body = json.loads(args.json)
    res = update_episode_labels(
        args.update_dir,
        boxhoehe=body.get("boxhoehe", ...),
        bauteil=body.get("bauteil", ...),
        position=body.get("position", ...),
        folienlage=body.get("folienlage", ...),
        notes=body.get("notes", ...),
        status=body.get("status"),
    )
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
