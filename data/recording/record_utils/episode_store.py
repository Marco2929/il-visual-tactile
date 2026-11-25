#!/usr/bin/env python3
"""Shared collection, episode, preview & label persistence helpers.

Reused by both `ui/record/server.py` (standalone Record Dashboard) and
`ui/deploy/server.py` (Unified Robotics Workbench) so demo & HG-DAgger
collections share one source of truth.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import episode_labels as el

RECORD_UTILS_DIR = pathlib.Path(__file__).resolve().parent
RECORDING_DIR = RECORD_UTILS_DIR.parent
EXTERNAL_HOST_ROOT = pathlib.Path(os.environ.get("RECORD_EXTERNAL_ROOT", "/mnt/data/data"))
LOCAL_EPISODES_ROOT = RECORDING_DIR / "episodes"
CONTAINER_NAME = os.environ.get("WORKBENCH_CONTAINER", "ros2_dev")
CONTAINER_EXTERNAL_ROOT = "/ros2_ws/data/recording/episodes/external"
CONTAINER_LOCAL_EPISODES_ROOT = "/ros2_ws/data/recording/episodes"


def to_container_episode_path(host_path: pathlib.Path) -> str:
    resolved = host_path.resolve()
    ext_res = EXTERNAL_HOST_ROOT.resolve()
    if resolved == ext_res or ext_res in resolved.parents:
        rel = resolved.relative_to(ext_res)
        return str(pathlib.Path(CONTAINER_EXTERNAL_ROOT) / rel)
    loc_res = LOCAL_EPISODES_ROOT.resolve()
    if resolved == loc_res or loc_res in resolved.parents:
        rel = resolved.relative_to(loc_res)
        return str(pathlib.Path(CONTAINER_LOCAL_EPISODES_ROOT) / rel)
    raise ValueError(f"Path outside allowed episode roots: {host_path}")


def collection_roots() -> List[pathlib.Path]:
    roots: List[pathlib.Path] = []
    if EXTERNAL_HOST_ROOT.is_dir():
        roots.append(EXTERNAL_HOST_ROOT)
    if LOCAL_EPISODES_ROOT.is_dir():
        roots.append(LOCAL_EPISODES_ROOT)
    return roots


def resolve_collection_dir(name: str) -> Optional[pathlib.Path]:
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    for root in collection_roots():
        cand = (root / name).resolve()
        if cand.is_dir() and root.resolve() in cand.parents:
            return cand
    return None


def resolve_episode_dir(col_name: str, ep_name: str) -> Optional[pathlib.Path]:
    cdir = resolve_collection_dir(col_name)
    if not cdir or not ep_name or "/" in ep_name or ep_name in (".", ".."):
        return None
    ep = (cdir / ep_name).resolve()
    if ep.is_dir() and ep.parent == cdir:
        return ep
    base = ep_name
    for suf in ("_success", "_failed"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break
    for cand_name in (base + "_success", base + "_failed", base):
        cand = (cdir / cand_name).resolve()
        if cand.is_dir() and cand.parent == cdir:
            return cand
    return None


def has_complete_labels(labels: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(labels, dict):
        return False
    all_parts = el.read_all_parts()
    return bool(
        labels.get("boxhoehe") in el.BOXHOEHEN
        and labels.get("bauteil") in all_parts
        and labels.get("position") in el.POSITIONEN
        and labels.get("folienlage") in el.FOLIENLAGEN
    )


def episode_index(ep_name: str) -> int:
    m = re.match(r"episode_([0-9]+)", ep_name)
    return int(m.group(1)) if m else -1


def list_collections() -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for root in collection_roots():
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith(".") or d.name.startswith("_trash"):
                continue
            eps = [
                e for e in d.iterdir()
                if e.is_dir() and e.name.startswith("episode_")
            ]
            if root == LOCAL_EPISODES_ROOT and not eps and d.name != "_mock_demo":
                continue
            if not eps and root == EXTERNAL_HOST_ROOT and d.name == "flexpi_runs":
                continue
            if d.name in seen:
                continue
            c_succ = c_fail = c_open = c_complete = c_dagger = 0
            for e in eps:
                st = el.status_of(e)
                if st == "success":
                    c_succ += 1
                elif st == "failed":
                    c_fail += 1
                else:
                    c_open += 1
                if "_dagger" in e.name or (e / "dagger_meta.json").is_file():
                    c_dagger += 1
                lab = el.read_json(e / "labels.json", None)
                if has_complete_labels(lab):
                    c_complete += 1
            seen[d.name] = {
                "name": d.name,
                "source": "mock" if d.name == "_mock_demo" else ("external" if root == EXTERNAL_HOST_ROOT else "local"),
                "total": len(eps),
                "success": c_succ,
                "failed": c_fail,
                "open": c_open,
                "dagger": c_dagger,
                "labelled": c_complete,
                "missing_labels": len(eps) - c_complete,
                "mtime": d.stat().st_mtime,
            }
    out = list(seen.values())
    out.sort(key=lambda x: (0 if x["name"] == "_mock_demo" else 1, -x["mtime"], x["name"]))
    return out


def list_episodes(col_name: str) -> Dict[str, Any]:
    cdir = resolve_collection_dir(col_name)
    if not cdir:
        return {"ok": False, "error": f"Unknown collection: {col_name}"}
    items = []
    c_succ = c_fail = c_open = c_complete = c_dagger = 0
    ep_dirs = sorted(
        (e for e in cdir.iterdir() if e.is_dir() and e.name.startswith("episode_")),
        key=lambda e: (episode_index(e.name), e.name),
        reverse=True,
    )
    for ep in ep_dirs:
        st = el.status_of(ep)
        if st == "success":
            c_succ += 1
        elif st == "failed":
            c_fail += 1
        else:
            c_open += 1
        lab = el.read_json(ep / "labels.json", None)
        dmeta = el.read_json(ep / "dagger_meta.json", None)
        is_dagger = bool("_dagger" in ep.name or dmeta is not None or (lab or {}).get("recording_mode") == "hg_dagger")
        if is_dagger:
            c_dagger += 1
        comp = has_complete_labels(lab)
        if comp:
            c_complete += 1
        has_front_rgb = (ep / "front_rgb").is_dir()
        has_start = (ep / el.PREVIEW_START).is_file() or has_front_rgb
        has_end = (ep / el.PREVIEW_END).is_file() or has_front_rgb
        items.append({
            "name": ep.name,
            "index": episode_index(ep.name),
            "status": st,
            "is_dagger": is_dagger,
            "dagger_meta": dmeta,
            "complete_labels": comp,
            "has_start_preview": has_start,
            "has_end_preview": has_end,
            "has_svo2": (ep / "recording.svo2").is_file(),
            "has_intervention_npy": (ep / "intervention.npy").is_file(),
            "extracted": has_front_rgb,
            "labels": lab or {},
        })
    return {
        "ok": True,
        "collection": col_name,
        "stats": {
            "total": len(items),
            "success": c_succ,
            "failed": c_fail,
            "open": c_open,
            "dagger": c_dagger,
            "labelled": c_complete,
            "missing_labels": len(items) - c_complete,
        },
        "episodes": items,
    }


def get_episode_detail(col_name: str, ep_name: str) -> Dict[str, Any]:
    ep = resolve_episode_dir(col_name, ep_name)
    if not ep:
        return {"ok": False, "error": f"Unknown episode: {col_name}/{ep_name}"}
    lab = el.read_json(ep / "labels.json", {}) or {}
    dmeta = el.read_json(ep / "dagger_meta.json", None)
    qa = el.read_json(ep / "qa_report.json", None)
    wrist_topics = el.read_json(ep / "wrist_camera_topics.json", None)
    has_front_rgb = (ep / "front_rgb").is_dir()
    svo_path = ep / "recording.svo2"
    return {
        "ok": True,
        "collection": col_name,
        "episode": ep.name,
        "status": el.status_of(ep),
        "is_dagger": bool("_dagger" in ep.name or dmeta is not None or lab.get("recording_mode") == "hg_dagger"),
        "dagger_meta": dmeta,
        "complete_labels": has_complete_labels(lab),
        "labels": lab,
        "qa_report": qa,
        "wrist_camera": wrist_topics,
        "extracted": has_front_rgb,
        "has_svo2": svo_path.is_file(),
        "has_intervention_npy": (ep / "intervention.npy").is_file(),
        "svo2_mb": round(svo_path.stat().st_size / (1024 * 1024), 1) if svo_path.is_file() else None,
        "has_start_preview": (ep / el.PREVIEW_START).is_file() or has_front_rgb or svo_path.is_file(),
        "has_end_preview": (ep / el.PREVIEW_END).is_file() or has_front_rgb or svo_path.is_file(),
    }


def find_preview_image(ep: pathlib.Path, which: str) -> Optional[Tuple[bytes, str]]:
    """Return (bytes, mime_type) for first ('start') or last ('end') front camera frame."""
    want_start = which == "start"
    cached = ep / (el.PREVIEW_START if want_start else el.PREVIEW_END)
    if cached.is_file():
        return cached.read_bytes(), "image/jpeg"

    fr = ep / "front_rgb"
    if fr.is_dir():
        imgs = sorted(
            p for p in fr.iterdir()
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        if imgs:
            target = imgs[0] if want_start else imgs[-1]
            mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
            return target.read_bytes(), mime

    svo = ep / "recording.svo2"
    if svo.is_file():
        try:
            c_ep = to_container_episode_path(ep)
            script = (
                "import os, pathlib, cv2, pyzed.sl as sl\n"
                f"ep = pathlib.Path({c_ep!r})\n"
                "init = sl.InitParameters()\n"
                "init.set_from_svo_file(str(ep / 'recording.svo2'))\n"
                "init.svo_real_time_mode = False\n"
                "cam = sl.Camera()\n"
                "if cam.open(init) == sl.ERROR_CODE.SUCCESS:\n"
                "    n = max(1, cam.get_number_of_frames())\n"
                "    mat = sl.Mat()\n"
                "    for idx, fn in ((0, 'preview_start.jpg'), (n - 1, 'preview_end.jpg')):\n"
                "        cam.set_svo_position(idx)\n"
                "        if cam.grab() == sl.ERROR_CODE.SUCCESS:\n"
                "            cam.retrieve_image(mat, sl.VIEW.LEFT)\n"
                "            bgr = mat.get_data()[:, :, :3]\n"
                "            cv2.imwrite(str(ep / fn), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])\n"
                "    cam.close()\n"
            )
            subprocess.run(
                ["docker", "exec", CONTAINER_NAME, "/usr/bin/python3", "-c", script],
                timeout=15.0,
                check=False,
                capture_output=True,
            )
            if cached.is_file():
                return cached.read_bytes(), "image/jpeg"
        except Exception:
            pass
    return None


def save_episode_label(col_name: str, ep_name: str, body: Dict[str, Any]) -> Dict[str, Any]:
    ep = resolve_episode_dir(col_name, ep_name)
    if not ep:
        return {"ok": False, "error": f"Unknown episode: {col_name}/{ep_name}"}

    patch: Dict[str, Any] = {}
    if "boxhoehe" in body:
        bh = body["boxhoehe"]
        if bh not in (*el.BOXHOEHEN.keys(), None, ""):
            return {"ok": False, "error": f"Invalid boxhoehe: {bh}"}
        patch["boxhoehe"] = bh or None
    if "bauteil" in body:
        bt = body["bauteil"]
        if bt not in (*el.read_all_parts().keys(), None, ""):
            return {"ok": False, "error": f"Invalid part: {bt}"}
        patch["bauteil"] = bt or None
    if "position" in body:
        pos = body["position"]
        if pos not in (*el.POSITIONEN.keys(), None, ""):
            return {"ok": False, "error": f"Invalid position: {pos}"}
        patch["position"] = pos or None
    if "folienlage" in body:
        fl = body["folienlage"]
        if fl not in (*el.FOLIENLAGEN.keys(), None, ""):
            return {"ok": False, "error": f"Invalid folienlage: {fl}"}
        patch["folienlage"] = fl or None
    if "notes" in body:
        patch["notes"] = str(body["notes"] or "").strip()
    if "status" in body and body["status"] in ("success", "failed"):
        patch["status"] = body["status"]

    try:
        res = el.update_episode_labels(
            ep,
            boxhoehe=patch.get("boxhoehe", ...),
            bauteil=patch.get("bauteil", ...),
            position=patch.get("position", ...),
            folienlage=patch.get("folienlage", ...),
            notes=patch.get("notes", ...),
            status=patch.get("status"),
        )
    except PermissionError:
        c_ep = to_container_episode_path(ep)
        cmd = [
            "docker", "exec", CONTAINER_NAME, "/usr/bin/python3",
            "/ros2_ws/data/recording/record_utils/episode_labels.py",
            "--update-dir", c_ep,
            "--json", json.dumps(patch),
        ]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15.0)
        res = json.loads(out.stdout.strip().splitlines()[-1])

    new_name = pathlib.Path(res["episode_dir"]).name
    return {
        "ok": True,
        "episode": new_name,
        "labels": res["labels"],
        "collection_data": list_episodes(col_name),
    }


def discard_episode(col_name: str, ep_name: str) -> Dict[str, Any]:
    ep = resolve_episode_dir(col_name, ep_name)
    if not ep or not ep.is_dir() or not ep.name.startswith("episode_"):
        return {"ok": False, "error": f"Unknown episode: {col_name}/{ep_name}"}

    try:
        shutil.rmtree(ep)
    except PermissionError:
        c_ep = to_container_episode_path(ep)
        subprocess.run(
            ["docker", "exec", CONTAINER_NAME, "rm", "-rf", c_ep],
            check=True,
            timeout=15.0,
        )
    except OSError as exc:
        return {"ok": False, "error": f"Failed to discard episode: {exc}"}

    return {
        "ok": True,
        "discarded": ep_name,
        "collection_data": list_episodes(col_name),
    }


def condition_catalog_dict() -> Dict[str, Any]:
    all_parts = el.read_all_parts()
    return {
        "boxhoehen": [
            {"code": k, "short": el.BOXHOEHEN[k]["code"], "label": el.BOXHOEHEN[k]["label"]}
            for k in el.HOEHEN_ORDER
        ],
        "bauteile": [
            {"code": k, "short": meta["code"], "label": meta["label"]}
            for k, meta in all_parts.items()
        ],
        "positionen": [{"code": k, "label": el.POSITIONEN[k]} for k in el.POSITION_ORDER],
        "folienlagen": [{"code": k, "label": el.FOLIENLAGEN[k]} for k in el.LAGEN_ORDER],
    }
