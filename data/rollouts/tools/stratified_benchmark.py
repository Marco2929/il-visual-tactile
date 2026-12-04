#!/usr/bin/env python3
"""Stratified, condition-balanced hardware rollout benchmark report.

Computes per-condition success rates (scene x position x Normal/Retry) and
condition-balanced macro averages so models with unequal run counts per
condition remain directly comparable.

Usage:
    python3 data/rollouts/tools/stratified_benchmark.py --since 2026-12-04
"""

import argparse
import collections
import datetime
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "data" / "rollouts" / "runs"
DEFAULT_OUT = (
    REPO_ROOT
    / "data"
    / "rollouts"
    / "analysis"
    / "reports"
    / "hardware_benchmark_2026-12-04.md"
)

# Short display metadata for known models
MODEL_INFO: Dict[str, Tuple[str, str, str, str]] = {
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


def _extract_pos(meta: Dict[str, Any], outcome: Dict[str, Any]) -> str:
    pc = str(meta.get("plan_code") or outcome.get("plan_code") or "")
    m = re.search(r"-(P[1-5])-", pc)
    if m:
        return m.group(1)
    sp = str(meta.get("start_position") or "")
    if re.fullmatch(r"P[1-5]", sp):
        return sp
    return "P1"


def _is_retry(meta: Dict[str, Any], outcome: Dict[str, Any]) -> bool:
    texts = [
        str(meta.get("notes") or ""),
        str(outcome.get("conditions") or ""),
        str(outcome.get("comment") or ""),
        " ".join(str(t) for t in (outcome.get("tags") or [])),
    ]
    joined = " ".join(texts).lower()
    return "retry" in joined


def _parse_verdict(outcome: Dict[str, Any]) -> str:
    if not outcome:
        return "unlabelled"
    v = str(outcome.get("verdict") or "").strip().lower()
    if v in ("success", "pass"):
        return "success"
    if v == "partial":
        return "partial"
    if v == "fail":
        return "fail"
    if v == "void":
        return "void"
    if outcome.get("success") is True:
        return "success"
    if outcome.get("success") is False:
        return "fail"
    return "unlabelled"


def _read_npz_metrics(npz_path: Path) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"z_min": None, "dt_ch": None, "n_chunks": None}
    try:
        import numpy as np
    except ImportError:
        return out
    if not npz_path.exists():
        return out
    try:
        z = np.load(str(npz_path), allow_pickle=True)
        tf = z["tf_pose"] if "tf_pose" in z.files else []
        ct = z["chunk_t"] if "chunk_t" in z.files else []
        out["n_chunks"] = float(len(ct))
        if len(tf):
            out["z_min"] = float(tf[:, 2].min())
        if len(ct) > 1:
            out["dt_ch"] = float(np.median(np.diff(ct)))
    except Exception:
        pass
    return out


def collect_runs(since_date: Optional[str]) -> List[Dict[str, Any]]:
    since_ts = 0.0
    if since_date:
        dt = datetime.datetime.strptime(since_date, "%Y-%m-%d")
        since_ts = dt.timestamp()

    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(RUNS_DIR.glob("*/rollout_*")):
        meta_fp = run_dir / "meta.json"
        if not meta_fp.exists():
            continue
        # Filter by started_wall / mtime
        try:
            meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        started_unix = float(meta.get("started_unix") or meta_fp.stat().st_mtime)
        # Note: started_unix may be UTC/local; fall back to mtime if clock offset
        if max(started_unix, meta_fp.stat().st_mtime) < since_ts:
            continue

        summary_fp = run_dir / "summary.json"
        outcome_fp = run_dir / "outcome.json"
        summary = json.loads(summary_fp.read_text(encoding="utf-8")) if summary_fp.exists() else {}
        outcome = json.loads(outcome_fp.read_text(encoding="utf-8")) if outcome_fp.exists() else {}

        # Skip empty warmup runs (0 chunks) unless explicitly labelled
        counts = summary.get("counts") or {}
        n_chunks_sum = int(counts.get("chunks", 0))
        verdict = _parse_verdict(outcome)
        if n_chunks_sum == 0 and verdict == "unlabelled":
            continue

        model = run_dir.parent.name
        scene = str(meta.get("scene") or outcome.get("scene") or "unknown")
        pos = _extract_pos(meta, outcome)
        mode = "Retry" if _is_retry(meta, outcome) else "Normal"
        cond = f"{scene} · {pos} · {mode}"
        dur = summary.get("duration_s")
        npz_m = _read_npz_metrics(run_dir / "rollout.npz")

        rows.append(
            {
                "model": model,
                "rollout": run_dir.name,
                "rel_path": f"{model}/{run_dir.name}",
                "scene": scene,
                "pos": pos,
                "mode": mode,
                "cond": cond,
                "verdict": verdict,
                "failure_mode": outcome.get("failure_mode"),
                "comment": str(outcome.get("comment") or "").strip(),
                "dur_s": float(dur) if dur is not None else None,
                "z_min": npz_m["z_min"],
                "dt_ch": npz_m["dt_ch"],
                "n_chunks": n_chunks_sum,
            }
        )
    return rows


def build_markdown(rows: List[Dict[str, Any]], since_date: Optional[str]) -> str:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    models = sorted({r["model"] for r in rows})
    judged = [r for r in rows if r["verdict"] in ("success", "partial", "fail")]
    unlabelled = [r for r in rows if r["verdict"] == "unlabelled"]
    voids = [r for r in rows if r["verdict"] == "void"]

    # Group judged runs by (model, cond)
    by_mc: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    all_conds = sorted({r["cond"] for r in judged})
    for r in judged:
        by_mc[(r["model"], r["cond"])].append(r)

    # Conditions covered by >= 2 models (fair head-to-head set)
    cond_model_counts = {
        c: sum(1 for m in models if (m, c) in by_mc) for c in all_conds
    }
    shared_conds = [c for c in all_conds if cond_model_counts[c] >= 2]

    def _rate(items: List[Dict[str, Any]]) -> float:
        if not items:
            return 0.0
        # Strict success rate (success = 1.0, partial/fail = 0.0)
        return sum(1.0 for x in items if x["verdict"] == "success") / len(items)

    def _soft_rate(items: List[Dict[str, Any]]) -> float:
        if not items:
            return 0.0
        return sum(
            1.0 if x["verdict"] == "success" else (0.5 if x["verdict"] == "partial" else 0.0)
            for x in items
        ) / len(items)

    lines: List[str] = []
    lines.append(f"# Stratifizierter Hardware-Benchmark — Stand {now_str}")
    lines.append("")
    lines.append(
        f"> Automatisch generiert durch [`stratified_benchmark.py`](../../tools/stratified_benchmark.py) "
        f"(Filter: `since={since_date or 'all'}`). "
        f"**Makro-Success** gewichtet jede getestete Bedingung (`Szene × Position × Normal/Retry`) "
        f"**gleich stark**, unabhängig von der Run-Anzahl pro Bedingung."
    )
    lines.append("")

    # 1. Balanced Macro Scoreboard
    lines.append("## 1. Balanciertes Scoreboard (Makro-Mittelwert pro Bedingung)")
    lines.append("")
    lines.append(
        "| Modell | Datensatz | Space | Sensorik | Bedingungen | Judged Runs | "
        "**Makro-Success (alle)** | **Makro-Success (gemeinsam)** | Ø Dauer (Norm / Retry) | `z_min`-Spanne | Ø `dt_ch` |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")

    summary_rows = []
    for m in models:
        m_judged = [r for r in judged if r["model"] == m]
        m_conds = [c for c in all_conds if (m, c) in by_mc]
        m_shared = [c for c in shared_conds if (m, c) in by_mc]
        macro_all = (
            100.0 * sum(_rate(by_mc[(m, c)]) for c in m_conds) / len(m_conds)
            if m_conds
            else None
        )
        macro_shared = (
            100.0 * sum(_rate(by_mc[(m, c)]) for c in m_shared) / len(m_shared)
            if m_shared
            else None
        )
        d_norm = [r["dur_s"] for r in m_judged if r["mode"] == "Normal" and r["dur_s"] is not None]
        d_ret = [r["dur_s"] for r in m_judged if r["mode"] == "Retry" and r["dur_s"] is not None]
        dur_str = (
            f"{(sum(d_norm)/len(d_norm)):.1f}s" if d_norm else "—"
        ) + " / " + (
            f"{(sum(d_ret)/len(d_ret)):.1f}s" if d_ret else "—"
        )
        # z_min spread within each scene (mean span across scenes with >=2 runs)
        by_sc_z: Dict[str, List[float]] = collections.defaultdict(list)
        for r in m_judged:
            if r["z_min"] is not None:
                by_sc_z[r["scene"]].append(r["z_min"])
        spans = [(max(v) - min(v)) * 1000.0 for v in by_sc_z.values() if len(v) >= 2]
        span_str = f"{sum(spans)/len(spans):.0f} mm" if spans else "—"
        dts = [r["dt_ch"] for r in m_judged if r["dt_ch"] is not None]
        dt_str = f"{sum(dts)/len(dts):.2f} s" if dts else "—"

        short, ds, space, sens = MODEL_INFO.get(m, (m, "?", "?", "?"))
        summary_rows.append((macro_shared if macro_shared is not None else -1.0, macro_all if macro_all is not None else -1.0, short, ds, space, sens, len(m_conds), len(m_judged), macro_all, macro_shared, dur_str, span_str, dt_str))

    for _, _, short, ds, space, sens, nc, nr, m_all, m_sh, dur_str, span_str, dt_str in sorted(summary_rows, reverse=True):
        s_all = f"**{m_all:.1f} %**" if m_all is not None else "*(unlab.)*"
        s_sh = f"**{m_sh:.1f} %**" if m_sh is not None else "—"
        lines.append(
            f"| **{short}** | `{ds}` | {space} | {sens} | {nc} | {nr} | {s_all} | {s_sh} | {dur_str} | {span_str} | {dt_str} |"
        )
    lines.append("")

    # 2. Stratified Matrix (Model x Condition)
    lines.append("## 2. Stratifizierte Matrix (`Modell × Bedingung`)")
    lines.append("")
    if all_conds:
        header = "| Modell | " + " | ".join(all_conds) + " |"
        sep = "|---|" + "|".join(["---:" for _ in all_conds]) + "|"
        lines.append(header)
        lines.append(sep)
        for m in models:
            short = MODEL_INFO.get(m, (m,))[0]
            cells = []
            for c in all_conds:
                items = by_mc.get((m, c), [])
                if not items:
                    cells.append("—")
                else:
                    n_s = sum(1 for x in items if x["verdict"] == "success")
                    n_p = sum(1 for x in items if x["verdict"] == "partial")
                    pct = 100.0 * n_s / len(items)
                    p_tag = f" (+{n_p}p)" if n_p else ""
                    cells.append(f"{n_s}/{len(items)}{p_tag} ({pct:.0f}%)")
            lines.append(f"| **{short}** | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines.append("*(Noch keine gelabelten Runs vorhanden.)*")
        lines.append("")

    # 3. Unlabelled / Open Runs (so nothing is forgotten!)
    lines.append(f"## 3. Noch ungelabelte Runs ({len(unlabelled)})")
    lines.append("")
    if unlabelled:
        lines.append("| Run | Bedingung | Dauer | `z_min` |")
        lines.append("|---|---|---:|---:|")
        for r in unlabelled:
            d_s = f"{r['dur_s']:.1f} s" if r["dur_s"] is not None else "—"
            z_s = f"{r['z_min']:+.3f} m" if r["z_min"] is not None else "—"
            lines.append(f"| [`{r['rel_path']}`](../../runs/{r['rel_path']}) | `{r['cond']}` | {d_s} | {z_s} |")
    else:
        lines.append("Alle gültigen Runs sind gelabelt!")
    lines.append("")

    if voids:
        lines.append(f"*(Ausgeschlossene `void`-Runs: {len(voids)})*")
        lines.append("")

    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-12-04", help="Include runs on/after YYYY-MM-DD (or 'all')")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output markdown report path")
    args = ap.parse_args()

    since = None if str(args.since).lower() == "all" else args.since
    rows = collect_runs(since)
    md = build_markdown(rows, since)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path} ({len(rows)} valid runs)")
    # Print compact scoreboard preview
    for line in md.splitlines():
        if line.startswith("|") or line.startswith("## "):
            print(line)


if __name__ == "__main__":
    main()
