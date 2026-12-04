import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { apiGet, apiPost } from '../api'
import {
  EvalCheckpointRow,
  EvalOverviewResponse,
  EvalOverviewRun,
  EvalTraceModeData,
  EvalTracesResponse,
  GateStatus,
} from '../types'

interface Props {
  theme: 'dark' | 'light'
  initialRunDir?: string | null
  onUseInDeploy: (run: EvalOverviewRun) => void
  onToast: (msg: string, isErr?: boolean) => void
}

function fmtNum(v: number | null | undefined, digits = 1, suffix = ''): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–'
  return `${v.toFixed(digits)}${suffix}`
}

function fmtSigned(v: number | null | undefined, digits = 1, suffix = ''): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '–'
  const sign = v > 0 ? '+' : ''
  return `${sign}${v.toFixed(digits)}${suffix}`
}

function runDisplayName(r: EvalOverviewRun): string {
  if (r.display_name) return r.display_name
  return r.run_name
    .replace(/^foil_lifting_wrist_recorded_action-maniflow_multimodal_policy-/, '')
    .replace(/^foil_lifting_wrist-maniflow_multimodal_policy-/, '')
    .replace(/^foil_lifting_relative-maniflow_multimodal_policy-/, 'rel-')
    .replace(/^abl_[a-z0-9_]+-/, '')
    .replace(/_seed0$/, '')
}

function runShortLabel(r: EvalOverviewRun): string {
  if (r.short_label) return r.short_label
  return runDisplayName(r).slice(0, 16)
}

function runActionType(r: EvalOverviewRun): string | null {
  return r.eval_summary?.action_type || r.action_type || null
}

function actionTypeBadge(actionType?: string | null): { label: string; cls: string } {
  if (actionType === 'inverse_controller') {
    return { label: 'inv_ctrl', cls: 'bg-emerald-950/70 border-emerald-600/70 text-emerald-300' }
  }
  if (actionType === 'recorded' || actionType === 'recorded_action') {
    return { label: 'recorded', cls: 'bg-rose-950/70 border-rose-600/70 text-rose-300' }
  }
  if (actionType === 'next_state') {
    return { label: 'state+1', cls: 'bg-sky-950/70 border-sky-600/70 text-sky-300' }
  }
  return { label: actionType || '?', cls: 'bg-slate-800 border-slate-700 text-slate-300' }
}

function gatePillClass(status?: GateStatus | null): string {
  if (status === 'PASS') return 'bg-emerald-950/80 border-emerald-500/70 text-emerald-300'
  if (status === 'WARN') return 'bg-amber-950/80 border-amber-500/70 text-amber-300'
  if (status === 'FAIL') return 'bg-red-950/80 border-red-500/70 text-red-300'
  return 'bg-slate-800/90 border-slate-700 text-slate-400'
}

function gateTileBg(status?: GateStatus | null): string {
  if (status === 'PASS') return 'bg-emerald-950/30 border-emerald-600/50'
  if (status === 'WARN') return 'bg-amber-950/30 border-amber-500/60'
  if (status === 'FAIL') return 'bg-red-950/35 border-red-500/70'
  return 'bg-[#0b1120]/70 border-slate-800'
}

// ============================================================================
// Chart 1: Checkpoint Epoch Sweep (SVG)
// ============================================================================
const EpochSweepChart: React.FC<{
  rows: EvalCheckpointRow[]
  bestEpoch: number | null
  realByCkpt?: Record<string, { epoch?: number | null; success_rate: number | null; n_judged: number; n_success: number; n_rollouts: number }>
  theme: 'dark' | 'light'
}> = ({ rows, bestEpoch, realByCkpt, theme }) => {
  const [metric, setMetric] = useState<'pos_mae_mm' | 'hand_mae_deg' | 'val_action_mse'>('pos_mae_mm')
  const [showPhases, setShowPhases] = useState(true)
  const [skipEp0, setSkipEp0] = useState(true)
  const [zoomY, setZoomY] = useState(true)

  const hasEp0 = useMemo(() => rows.length > 2 && rows.some((r) => r.epoch === 0), [rows])
  const sorted = useMemo(() => {
    const s = [...rows].sort((a, b) => a.epoch - b.epoch)
    return skipEp0 && hasEp0 ? s.filter((r) => r.epoch > 0) : s
  }, [rows, skipEp0, hasEp0])
  const W = 540
  const H = 220
  const padL = 46
  const padR = 16
  const padT = 18
  const padB = 30
  const plotW = W - padL - padR
  const plotH = H - padT - padB

  const gridCol = theme === 'dark' ? '#1e293b' : '#e2e8f0'
  const textCol = theme === 'dark' ? '#94a3b8' : '#475569'

  const getVal = (r: EvalCheckpointRow): number | null => {
    const v = r[metric]
    return typeof v === 'number' && Number.isFinite(v) ? v : null
  }

  const phaseSeries = useMemo(() => {
    if (!showPhases || metric === 'hand_mae_deg') return []
    const keys = [
      { k: 'approach', label: 'Approach', color: '#38bdf8' },
      { k: 'search', label: 'Search', color: '#f59e0b' },
      { k: 'transition', label: 'Grasp', color: '#f43f5e' },
      { k: 'hold', label: 'Hold/Lift', color: '#a78bfa' },
    ]
    return keys.map(({ k, label, color }) => ({
      label,
      color,
      pts: sorted
        .map((r) => {
          const src = metric === 'pos_mae_mm' ? r.phase_pos_mae_mm : r.phase_mse
          const v = src?.[k]
          return typeof v === 'number' && Number.isFinite(v) ? { ep: r.epoch, v } : null
        })
        .filter((x): x is { ep: number; v: number } => x !== null),
    }))
  }, [sorted, showPhases, metric])

  const mainPts = sorted
    .map((r) => {
      const v = getVal(r)
      return v !== null ? { ep: r.epoch, v, stem: r.ckpt_stem } : null
    })
    .filter((x): x is { ep: number; v: number; stem: string } => x !== null)

  if (!mainPts.length) {
    return <div className="text-xs text-slate-400 py-8 text-center">No checkpoint sweep data available yet.</div>
  }

  const allVals = [
    ...mainPts.map((p) => p.v),
    ...phaseSeries.flatMap((s) => s.pts.map((p) => p.v)),
  ]
  const minEp = Math.min(...mainPts.map((p) => p.ep))
  const maxEp = Math.max(...mainPts.map((p) => p.ep))
  const vMinRaw = Math.min(...allVals)
  const vMaxRaw = Math.max(...allVals)
  const vSpan = Math.max(vMaxRaw - vMinRaw, vMaxRaw * 0.08, 1e-4)
  const yMin = zoomY ? Math.max(0, vMinRaw - vSpan * 0.18) : 0
  const yMax = vMaxRaw + vSpan * 0.14 || 1

  const xOf = (ep: number) =>
    maxEp === minEp ? padL + plotW / 2 : padL + ((ep - minEp) / (maxEp - minEp)) * plotW
  const yOf = (v: number) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH

  const pathOf = (pts: Array<{ ep: number; v: number }>) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.ep).toFixed(1)},${yOf(p.v).toFixed(1)}`).join(' ')

  const realMarkers: Array<{ ep: number; v: number; sr: number | null; label: string }> = []
  if (realByCkpt) {
    for (const agg of Object.values(realByCkpt)) {
      if (agg.epoch === null || agg.epoch === undefined) continue
      const match = mainPts.find((p) => p.ep === agg.epoch)
      if (!match) continue
      const sr = agg.success_rate
      const lbl =
        agg.n_judged > 0
          ? `Real ${agg.n_success}/${agg.n_judged} (${Math.round((sr ?? 0) * 100)}%)`
          : `Real ${agg.n_rollouts} (unlabelled)`
      realMarkers.push({ ep: match.ep, v: match.v, sr, label: lbl })
    }
  }

  const unit = metric === 'pos_mae_mm' ? 'mm' : metric === 'hand_mae_deg' ? '°' : ''
  const digits = metric === 'val_action_mse' ? 4 : 1

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800">
          {(
            [
              ['pos_mae_mm', '3D Pos (mm)'],
              ['hand_mae_deg', 'Hand (°)'],
              ['val_action_mse', 'Val MSE'],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => setMetric(k)}
              className={`px-2 py-1 rounded text-[11px] font-bold cursor-pointer ${
                metric === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-3">
          {hasEp0 && (
            <label className="flex items-center gap-1 text-[11px] text-slate-400 cursor-pointer">
              <input
                type="checkbox"
                checked={skipEp0}
                onChange={(e) => setSkipEp0(e.target.checked)}
                className="accent-sky-500"
              />
              Skip E0
            </label>
          )}
          <label className="flex items-center gap-1 text-[11px] text-slate-400 cursor-pointer">
            <input
              type="checkbox"
              checked={zoomY}
              onChange={(e) => setZoomY(e.target.checked)}
              className="accent-sky-500"
            />
            Zoom Y
          </label>
          {metric !== 'hand_mae_deg' && (
            <label className="flex items-center gap-1 text-[11px] text-slate-400 cursor-pointer">
              <input
                type="checkbox"
                checked={showPhases}
                onChange={(e) => setShowPhases(e.target.checked)}
                className="accent-sky-500"
              />
              Phases
            </label>
          )}
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = padT + plotH * (1 - f)
          const val = yMin + (yMax - yMin) * f
          return (
            <g key={f}>
              <line x1={padL} x2={W - padR} y1={y} y2={y} stroke={gridCol} strokeWidth={1} />
              <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize={9.5} fill={textCol} className="tabular-mono">
                {val.toFixed(digits)}
              </text>
            </g>
          )
        })}

        {phaseSeries.map((s) => (
          <g key={s.label}>
            {s.pts.length > 1 && (
              <path
                d={pathOf(s.pts)}
                fill="none"
                stroke={s.color}
                strokeWidth={1.6}
                strokeDasharray="4 3"
                opacity={0.85}
              />
            )}
            {s.pts.map((p) => (
              <circle key={`${s.label}-${p.ep}`} cx={xOf(p.ep)} cy={yOf(p.v)} r={2.4} fill={s.color} opacity={0.9}>
                <title>
                  {s.label} Ep {p.ep}: {p.v.toFixed(digits)}
                  {unit}
                </title>
              </circle>
            ))}
          </g>
        ))}

        {mainPts.length > 1 && (
          <path d={pathOf(mainPts)} fill="none" stroke="#10b981" strokeWidth={2.5} strokeLinejoin="round" />
        )}

        {mainPts.map((p) => {
          const isBest = p.ep === bestEpoch
          return (
            <g key={p.ep}>
              <circle
                cx={xOf(p.ep)}
                cy={yOf(p.v)}
                r={isBest ? 5.5 : 3.5}
                fill={isBest ? '#fbbf24' : '#10b981'}
                stroke={theme === 'dark' ? '#0b1120' : '#ffffff'}
                strokeWidth={1.5}
              >
                <title>
                  Ep {p.ep}: {p.v.toFixed(digits)}
                  {unit}
                  {isBest ? ' (Best)' : ''}
                </title>
              </circle>
              <text
                x={xOf(p.ep)}
                y={H - 10}
                textAnchor="middle"
                fontSize={9.5}
                fill={isBest ? '#fbbf24' : textCol}
                fontWeight={isBest ? 700 : 400}
                className="tabular-mono"
              >
                E{p.ep}
              </text>
            </g>
          )
        })}

        {realMarkers.map((m) => {
          const cx = xOf(m.ep)
          const cy = Math.max(padT + 10, yOf(m.v) - 14)
          const fill = m.sr === null ? '#94a3b8' : m.sr >= 0.7 ? '#22c55e' : m.sr >= 0.35 ? '#f59e0b' : '#ef4444'
          return (
            <g key={`real-${m.ep}`}>
              <polygon
                points={`${cx},${cy - 6} ${cx + 6},${cy} ${cx},${cy + 6} ${cx - 6},${cy}`}
                fill={fill}
                stroke="#ffffff"
                strokeWidth={1.2}
              >
                <title>
                  Ep {m.ep} — {m.label}
                </title>
              </polygon>
            </g>
          )
        })}
      </svg>

      <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-400">
        <span className="flex items-center gap-1">
          <span className="inline-block w-2.5 h-0.5 bg-emerald-400" /> Overall
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block w-2 h-2 rounded-full bg-amber-400" /> Best Epoch
        </span>
        {showPhases && metric !== 'hand_mae_deg' && (
          <>
            <span className="flex items-center gap-1">
              <span className="inline-block w-2.5 h-0.5 bg-sky-400" /> Approach
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-2.5 h-0.5 bg-amber-400" /> Search
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-2.5 h-0.5 bg-rose-500" /> Grasp
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-2.5 h-0.5 bg-violet-400" /> Hold/Lift
            </span>
          </>
        )}
        {realMarkers.length > 0 && (
          <span className="flex items-center gap-1">
            <span className="inline-block w-2 h-2 rotate-45 bg-emerald-400 border border-white" /> Tested on Robot
          </span>
        )}
      </div>
    </div>
  )
}

// ============================================================================
// Chart 2: Modality Sensitivity Horizontal Bar Chart
// ============================================================================
const ModalityAblationChart: React.FC<{
  ablation: Record<string, { ratio_vs_full?: number | null; pos_mae_mm?: number | null; xy_search_ratio_vs_full?: number | null }>
}> = ({ ablation }) => {
  const entries = [
    { key: 'shuffle_wrist', label: 'Wrist RGB (shuffle)', desc: 'Camera grounding' },
    { key: 'shuffle_pc', label: 'Point Cloud (shuffle)', desc: '3D geometry usage' },
    { key: 'shuffle_state', label: 'Robot State (shuffle)', desc: 'Proprioception' },
    { key: 'zero_state', label: 'Robot State (zero)', desc: 'State collapse' },
  ].filter((e) => ablation[e.key] !== undefined)

  if (!entries.length) {
    return <div className="text-xs text-slate-400 py-8 text-center">No modality ablation data available yet.</div>
  }

  const maxRatio = Math.max(2.5, ...entries.map((e) => Number(ablation[e.key]?.ratio_vs_full ?? 1)))

  return (
    <div className="space-y-3 py-1">
      {entries.map((e) => {
        const d = ablation[e.key]
        const ratio = Number(d?.ratio_vs_full ?? 1)
        const pct = Math.min(100, (ratio / maxRatio) * 100)
        const refPct = Math.min(100, (1.0 / maxRatio) * 100)
        const isVision = e.key === 'shuffle_wrist' || e.key === 'shuffle_pc'
        const barColor =
          isVision && ratio < 1.12
            ? 'bg-amber-500/80'
            : e.key === 'shuffle_wrist'
            ? 'bg-sky-500'
            : e.key === 'shuffle_pc'
            ? 'bg-indigo-500'
            : e.key === 'shuffle_state'
            ? 'bg-emerald-500'
            : 'bg-rose-500'

        return (
          <div key={e.key} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <div>
                <span className="font-semibold text-slate-200">{e.label}</span>
                <span className="ml-2 text-[10px] text-slate-500">{e.desc}</span>
              </div>
              <div className="tabular-mono flex items-center gap-2">
                <span className="text-[11px] text-slate-400">
                  {d?.pos_mae_mm !== null && d?.pos_mae_mm !== undefined ? `${d.pos_mae_mm.toFixed(1)}mm` : ''}
                </span>
                <span
                  className={`font-bold text-xs ${
                    isVision && ratio < 1.12 ? 'text-amber-400' : ratio >= 1.3 ? 'text-sky-300' : 'text-slate-200'
                  }`}
                >
                  {ratio.toFixed(2)}×
                </span>
              </div>
            </div>
            <div className="relative h-4 rounded-md bg-[#0b1120] border border-slate-800 overflow-hidden">
              <div className={`h-full rounded-md transition-all ${barColor}`} style={{ width: `${pct}%` }} />
              <div
                className="absolute top-0 bottom-0 w-[1.5px] bg-slate-300/70"
                style={{ left: `${refPct}%` }}
                title="1.0× Baseline (full input)"
              />
            </div>
          </div>
        )
      })}
      <div className="flex items-center justify-between text-[10px] text-slate-500 pt-1">
        <span>Vertical line = 1.0× (no effect when corrupted)</span>
        <span>Higher = stronger reliance on modality</span>
      </div>
    </div>
  )
}

// ============================================================================
// Chart 3: DRTC/RTC + FZI-Plant Dry-Run Trajectory Overlay (Z + Speed)
// ============================================================================
const DryRunTrajectoryChart: React.FC<{
  traces: EvalTracesResponse['data'] | null
  loading: boolean
  theme: 'dark' | 'light'
}> = ({ traces, loading, theme }) => {
  const [epIdx, setEpIdx] = useState(0)
  const [mode, setMode] = useState<'closed_loop' | 'open_loop'>('closed_loop')

  useEffect(() => {
    setEpIdx(0)
  }, [traces?.run_dir, traces?.ckpt_stem])

  if (loading) {
    return <div className="text-xs text-slate-400 py-10 text-center">Loading dry-run trajectories…</div>
  }
  if (!traces || !traces.episodes?.length) {
    return (
      <div className="text-xs text-slate-400 py-10 text-center">
        No `eval_traces.json` found — run Offline Eval to generate DRTC/RTC + FZI plant dry-run plots.
      </div>
    )
  }

  const ep = traces.episodes[Math.min(epIdx, traces.episodes.length - 1)]
  const d: EvalTraceModeData = ep[mode]
  const m = d.metrics || {}

  const W = 880
  const Hz = 200
  const Hv = 120
  const padL = 52
  const padR = 16
  const padT = 16
  const padB = 24
  const plotW = W - padL - padR
  const plotHz = Hz - padT - padB
  const plotHv = Hv - padT - padB

  const gridCol = theme === 'dark' ? '#1e293b' : '#e2e8f0'
  const textCol = theme === 'dark' ? '#94a3b8' : '#475569'

  const tMax = Math.max(0.5, d.t_s[d.t_s.length - 1] || 1)
  const xOf = (t: number) => padL + (t / tMax) * plotW

  const allZ = [...d.z_demo_mm, ...d.z_target_mm, ...d.z_exec_mm, d.z_demo_min_mm]
  const zMinRaw = Math.min(...allZ)
  const zMaxRaw = Math.max(...allZ)
  const zSpan = Math.max(20, zMaxRaw - zMinRaw)
  const zMin = zMinRaw - zSpan * 0.1
  const zMax = zMaxRaw + zSpan * 0.08
  const yZ = (z: number) => padT + plotHz - ((z - zMin) / (zMax - zMin)) * plotHz

  const allV = [...d.v_demo_mms, ...d.v_exec_mms]
  const vMax = Math.max(40, ...allV) * 1.12
  const yV = (v: number) => padT + plotHv - (Math.max(0, v) / vMax) * plotHv

  const buildPath = (ts: number[], ys: number[], yFn: (v: number) => number) =>
    ts.map((t, i) => `${i === 0 ? 'M' : 'L'}${xOf(t).toFixed(1)},${yFn(ys[i]).toFixed(1)}`).join(' ')

  const floorY = yZ(d.z_demo_min_mm)
  const zErr = m.z_min_err_mm
  const execColor = zErr !== null && zErr !== undefined && zErr < -15 ? '#ef4444' : '#10b981'

  // Height-banded descent speed (middle 70% of Z drop, stop-time independent) + Sawtooth chunk dip %
  const epKin = (() => {
    const ts = d.t_s
    const zs = d.z_exec_mm
    const zd = d.z_demo_mm
    const vs = d.v_exec_mms
    const cts = d.chunk_t_s ?? []
    const calcDescent = (tArr: number[], zArr: number[]) => {
      if (zArr.length < 8) return null
      let iMin = 0
      for (let i = 1; i < zArr.length; i++) if (zArr[i] < zArr[iMin]) iMin = i
      if (iMin < 4) return null
      const z0 = zArr[0]
      const zMinV = zArr[iMin]
      const drop = z0 - zMinV
      if (drop < 30) return null
      const zHi = z0 - 0.15 * drop
      const zLo = zMinV + 0.15 * drop
      let iHi = -1
      let iLo = -1
      for (let i = 0; i <= iMin; i++) {
        if (iHi < 0 && zArr[i] <= zHi) iHi = i
        if (iLo < 0 && zArr[i] <= zLo) iLo = i
      }
      if (iHi < 0 || iLo <= iHi) return null
      const dt = tArr[iLo] - tArr[iHi]
      if (dt <= 0.05) return null
      return { vz: (zArr[iHi] - zArr[iLo]) / dt, dt }
    }
    const execD = calcDescent(ts, zs)
    const demoD = calcDescent(ts, zd)
    const dips: number[] = []
    const tEnd = ts[ts.length - 1] ?? 0
    for (let k = 0; k < cts.length; k++) {
      const ct = cts[k]
      const ctNext = k + 1 < cts.length ? cts[k + 1] : tEnd
      if (ctNext - ct < 0.3) continue
      const seamV: number[] = []
      const midV: number[] = []
      for (let i = 0; i < ts.length; i++) {
        if (ts[i] >= ct && ts[i] <= ct + 0.2) seamV.push(vs[i])
        else if (ts[i] >= ct + 0.22 && ts[i] <= ctNext - 0.05) midV.push(vs[i])
      }
      if (seamV.length && midV.length) {
        midV.sort((a, b) => a - b)
        const vMid = midV[Math.floor(midV.length / 2)]
        const vSeam = Math.min(...seamV)
        if (vMid > 25) dips.push(((vMid - vSeam) / vMid) * 100)
      }
    }
    dips.sort((a, b) => a - b)
    const sawDip = dips.length ? dips[Math.floor(dips.length / 2)] : null
    return {
      vz: execD?.vz ?? null,
      dt: execD?.dt ?? null,
      ratio: execD && demoD && demoD.vz > 1 ? execD.vz / demoD.vz : null,
      sawDip,
    }
  })()

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          {traces.episodes.map((e, i) => (
            <button
              key={e.episode_id}
              type="button"
              onClick={() => setEpIdx(i)}
              className={`px-2.5 py-1 rounded-lg text-xs font-bold tabular-mono border cursor-pointer ${
                i === epIdx
                  ? 'bg-sky-600 text-white border-sky-400'
                  : 'bg-[#0b1120] text-slate-300 border-slate-700 hover:border-slate-500'
              }`}
            >
              Val Ep {e.episode_id}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800">
          {(
            [
              ['closed_loop', 'Closed-Loop Proprio (Real Drift)'],
              ['open_loop', 'Open-Loop Proprio (Demo State)'],
            ] as const
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              onClick={() => setMode(k)}
              className={`px-2.5 py-1 rounded text-[11px] font-bold cursor-pointer ${
                mode === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {/* Inline KPI strip for selected episode */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Z-Min Error</div>
          <div
            className={`text-sm font-extrabold tabular-mono ${
              zErr !== null && zErr !== undefined && zErr < -15
                ? 'text-red-400'
                : zErr !== null && zErr !== undefined && zErr > 18
                ? 'text-amber-400'
                : 'text-emerald-400'
            }`}
          >
            {fmtSigned(zErr, 1, ' mm')}
          </div>
        </div>
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2" title="Vertical descent speed across middle 70% of Z drop (independent of stop timing)">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Descent Speed</div>
          <div className="text-sm font-extrabold tabular-mono text-slate-100">
            {fmtNum(epKin.vz, 0, ' mm/s')}
            {epKin.ratio !== null && <span className="text-[10px] text-slate-400 ml-1">({epKin.ratio.toFixed(2)}×)</span>}
          </div>
        </div>
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2" title="Median speed drop right after chunk boundaries vs. mid-chunk speed (0% = smooth, >15% = sawtooth)">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Sawtooth Dip</div>
          <div
            className={`text-sm font-extrabold tabular-mono ${
              epKin.sawDip !== null && epKin.sawDip > 20
                ? 'text-amber-400'
                : epKin.sawDip !== null && epKin.sawDip <= 8
                ? 'text-emerald-400'
                : 'text-slate-100'
            }`}
          >
            {epKin.sawDip !== null ? `${Math.max(0, epKin.sawDip).toFixed(0)}%` : '–'}
          </div>
        </div>
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Seam Pullback</div>
          <div className="text-sm font-extrabold tabular-mono text-slate-100">
            {fmtSigned(m.seam_pullback_p50_mm, 1, ' mm')}
          </div>
        </div>
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Speed CV</div>
          <div className="text-sm font-extrabold tabular-mono text-slate-100">{fmtNum(m.cv_actual, 2)}</div>
        </div>
        <div className="bg-[#0b1120]/80 border border-slate-800 rounded-xl px-3 py-2">
          <div className="text-[10px] text-slate-400 uppercase font-semibold">Hand Desync</div>
          <div className="text-sm font-extrabold tabular-mono text-slate-100">{fmtNum(m.hand_desync_deg, 1, '°')}</div>
        </div>
      </div>

      {/* Z Trajectory SVG */}
      <div className="bg-[#0b1120]/80 rounded-xl border border-slate-800 p-2">
        <div className="flex flex-wrap items-center justify-between px-2 pb-1 text-[10px] text-slate-400">
          <span className="font-bold text-slate-200 uppercase tracking-wider">Z Height (mm) — FZI Plant + DRTC/RTC</span>
          <div className="flex flex-wrap items-center gap-3">
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-slate-400" /> Demo
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-sky-400" /> Target (RTC)
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5" style={{ backgroundColor: execColor }} /> Exec (FZI Plant)
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-red-500" /> Demo Floor ({d.z_demo_min_mm.toFixed(0)}mm)
            </span>
          </div>
        </div>
        <svg viewBox={`0 0 ${W} ${Hz}`} className="w-full h-auto select-none">
          <rect
            x={padL}
            y={Math.min(Hz - padB, floorY)}
            width={plotW}
            height={Math.max(0, Hz - padB - Math.min(Hz - padB, floorY))}
            fill="#ef4444"
            opacity={0.09}
          />
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const y = padT + plotHz * (1 - f)
            const val = zMin + (zMax - zMin) * f
            return (
              <g key={f}>
                <line x1={padL} x2={W - padR} y1={y} y2={y} stroke={gridCol} strokeWidth={1} />
                <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize={9.5} fill={textCol} className="tabular-mono">
                  {val.toFixed(0)}
                </text>
              </g>
            )
          })}

          {(d.chunk_t_s ?? []).map((ct, idx) => (
            <line
              key={idx}
              x1={xOf(ct)}
              x2={xOf(ct)}
              y1={padT}
              y2={Hz - padB}
              stroke={theme === 'dark' ? '#334155' : '#cbd5e1'}
              strokeWidth={0.8}
              strokeDasharray="2 4"
            />
          ))}

          <line x1={padL} x2={W - padR} y1={floorY} y2={floorY} stroke="#ef4444" strokeWidth={1.3} strokeDasharray="5 4" />

          {d.pinch_demo_t_s !== null && d.pinch_demo_t_s !== undefined && (
            <g>
              <line x1={xOf(d.pinch_demo_t_s)} x2={xOf(d.pinch_demo_t_s)} y1={padT} y2={Hz - padB} stroke="#94a3b8" strokeWidth={1.2} />
              <text x={xOf(d.pinch_demo_t_s) + 3} y={padT + 10} fontSize={9} fill="#94a3b8">
                Pinch Demo
              </text>
            </g>
          )}
          {d.pinch_exec_t_s !== null && d.pinch_exec_t_s !== undefined && (
            <g>
              <line x1={xOf(d.pinch_exec_t_s)} x2={xOf(d.pinch_exec_t_s)} y1={padT} y2={Hz - padB} stroke="#f59e0b" strokeWidth={1.4} />
              <text x={xOf(d.pinch_exec_t_s) + 3} y={padT + 20} fontSize={9} fill="#f59e0b">
                Pinch Exec
              </text>
            </g>
          )}

          <path d={buildPath(d.t_s, d.z_demo_mm, yZ)} fill="none" stroke="#94a3b8" strokeWidth={1.8} strokeDasharray="5 3" />
          <path d={buildPath(d.t_s, d.z_target_mm, yZ)} fill="none" stroke="#38bdf8" strokeWidth={1.5} opacity={0.85} />
          <path d={buildPath(d.t_s, d.z_exec_mm, yZ)} fill="none" stroke={execColor} strokeWidth={2.4} />

          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const t = tMax * f
            return (
              <text key={f} x={xOf(t)} y={Hz - 6} textAnchor="middle" fontSize={9.5} fill={textCol} className="tabular-mono">
                {t.toFixed(1)}s
              </text>
            )
          })}
        </svg>
      </div>

      {/* Speed Profile SVG */}
      <div className="bg-[#0b1120]/80 rounded-xl border border-slate-800 p-2">
        <div className="flex items-center justify-between px-2 pb-1 text-[10px] text-slate-400">
          <span className="font-bold text-slate-200 uppercase tracking-wider">
            End-Effector Speed (mm/s) — Vertical Lines = Chunk Boundaries
          </span>
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-slate-500" /> Demo Speed
            </span>
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-0.5 bg-sky-400" /> Exec Speed
            </span>
          </div>
        </div>
        <svg viewBox={`0 0 ${W} ${Hv}`} className="w-full h-auto select-none">
          {[0, 0.5, 1].map((f) => {
            const y = padT + plotHv * (1 - f)
            const val = vMax * f
            return (
              <g key={f}>
                <line x1={padL} x2={W - padR} y1={y} y2={y} stroke={gridCol} strokeWidth={1} />
                <text x={padL - 6} y={y + 3.5} textAnchor="end" fontSize={9.5} fill={textCol} className="tabular-mono">
                  {val.toFixed(0)}
                </text>
              </g>
            )
          })}
          {(d.chunk_t_s ?? []).map((ct, idx) => (
            <line
              key={idx}
              x1={xOf(ct)}
              x2={xOf(ct)}
              y1={padT}
              y2={Hv - padB}
              stroke="#f59e0b"
              opacity={0.35}
              strokeWidth={1}
            />
          ))}
          <path d={buildPath(d.t_s, d.v_demo_mms, yV)} fill="none" stroke="#64748b" strokeWidth={1.4} strokeDasharray="4 3" />
          <path d={buildPath(d.t_s, d.v_exec_mms, yV)} fill="none" stroke="#38bdf8" strokeWidth={2.0} />
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const t = tMax * f
            return (
              <text key={f} x={xOf(t)} y={Hv - 6} textAnchor="middle" fontSize={9.5} fill={textCol} className="tabular-mono">
                {t.toFixed(1)}s
              </text>
            )
          })}
        </svg>
      </div>
    </div>
  )
}

// ============================================================================
// Chart 4: Offline <-> Real Hardware Scatter Plot
// ============================================================================
type ScatterXKey =
  | 'z_min_err'
  | 'descent_vz'
  | 'sawtooth_dip'
  | 'seam_pullback'
  | 'pos_mae'
  | 'cv_actual'
  | 'val_mse'

const OfflineRealScatterChart: React.FC<{
  runs: EvalOverviewRun[]
  selectedRunDir: string | null
  onSelectRun: (runDir: string) => void
  theme: 'dark' | 'light'
}> = ({ runs, selectedRunDir, onSelectRun, theme }) => {
  const [xKey, setXKey] = useState<ScatterXKey>('z_min_err')

  const getX = (r: EvalOverviewRun): number | null => {
    const ev = r.eval_summary
    if (!ev) return null
    const cl = ev.dryrun?.closed_loop
    if (xKey === 'z_min_err') return cl?.z_min_err_p50_mm ?? null
    if (xKey === 'descent_vz') return cl?.descent_vz_mms ?? null
    if (xKey === 'sawtooth_dip') return cl?.sawtooth_dip_pct !== null && cl?.sawtooth_dip_pct !== undefined ? Math.max(0, cl.sawtooth_dip_pct) : null
    if (xKey === 'pos_mae') return ev.best_pos_mae_mm ?? null
    if (xKey === 'seam_pullback') return cl?.seam_pullback_p50_mm ?? null
    if (xKey === 'cv_actual') return cl?.cv_actual ?? null
    return ev.best_val_action_mse ?? null
  }

  const pts = useMemo(() => {
    return runs
      .map((r) => {
        const x = getX(r)
        if (x === null || Number.isNaN(x)) return null
        const rr = r.real_rollouts
        const sr = rr && rr.n_judged > 0 && rr.success_rate !== null ? rr.success_rate * 100 : null
        return {
          run: r,
          x,
          y: sr,
          nJudged: rr?.n_judged ?? 0,
          nRollouts: rr?.n_rollouts ?? 0,
          realVz: rr?.descent_vz_mms ?? null,
          actionType: runActionType(r) || 'unknown',
        }
      })
      .filter((p): p is NonNullable<typeof p> => p !== null)
  }, [runs, xKey])

  // Wide aspect ratio matching the full-width card so text stays crisp and never overlaps
  const W = 880
  const H = 300
  const padL = 52
  const padR = 32
  const padT = 22
  const plotH = 178
  const plotBottom = padT + plotH // 200
  const xTickY = plotBottom + 16  // 216
  const sepY = plotBottom + 32    // 232
  const untestedY = plotBottom + 66 // 266
  const plotW = W - padL - padR

  const gridCol = theme === 'dark' ? '#1e293b' : '#e2e8f0'
  const textCol = theme === 'dark' ? '#94a3b8' : '#475569'
  const laneBg = theme === 'dark' ? '#0b1120' : '#f1f5f9'

  if (!pts.length) {
    return (
      <div className="text-xs text-slate-400 py-8 text-center">
        No evaluated models available for cross-model comparison yet.
      </div>
    )
  }

  const xs = pts.map((p) => p.x)
  let xMin = Math.min(...xs)
  let xMax = Math.max(...xs)
  if (xKey === 'z_min_err') {
    xMin = Math.min(xMin, -25)
    xMax = Math.max(xMax, 25)
  } else if (xKey === 'sawtooth_dip' || xKey === 'descent_vz') {
    xMin = Math.min(xMin, 0)
  }
  const xPad = Math.max(xKey === 'val_mse' ? 0.005 : xKey === 'cv_actual' ? 0.08 : 8, (xMax - xMin) * 0.12)
  xMin -= xPad
  xMax += xPad

  const xOf = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * plotW
  const yOf = (pct: number) => padT + plotH - (pct / 100) * plotH

  const colorOf = (at: string) =>
    at === 'inverse_controller'
      ? '#10b981'
      : at === 'recorded' || at === 'recorded_action'
      ? '#f43f5e'
      : '#38bdf8'

  const xLabel =
    xKey === 'z_min_err'
      ? 'Dry-Run Z-Min Error (mm) — 0 mm ideal, green = safe corridor (-15..+18 mm)'
      : xKey === 'descent_vz'
      ? 'Height-Banded Descent Speed (mm/s, middle 70% of Z drop) — ~85–95 mm/s matches demo'
      : xKey === 'sawtooth_dip'
      ? 'Sawtooth Chunk Dip (% speed drop at chunk seams) — 0% = smooth, >15% = start-stop'
      : xKey === 'pos_mae'
      ? '3D Position MAE (mm) — lower is better'
      : xKey === 'seam_pullback'
      ? 'Chunk Seam Pullback (mm) — 0 mm ideal, negative = backward jerk'
      : xKey === 'cv_actual'
      ? 'Speed CV (smoothness) — lower is smoother'
      : 'Validation Action MSE (normalized)'

  // Greedy label placement so nearby points never collide
  const placed = (() => {
    const items = pts.map((p) => {
      const cx = xOf(p.x)
      const cy = p.y !== null ? yOf(p.y) : untestedY
      const r = p.y !== null ? Math.min(11, 5.5 + Math.sqrt(p.nJudged) * 1.3) : 5.5
      return { ...p, cx, cy, r, labelX: cx, labelY: cy - r - 6, anchor: 'middle' as 'middle' | 'start' | 'end' }
    })
    items.sort((a, b) => a.cx - b.cx)
    const boxes: Array<{ x0: number; x1: number; y0: number; y1: number }> = []
    for (const it of items) {
      const lbl = runShortLabel(it.run)
      const halfW = Math.max(36, lbl.length * 3.6)
      const candidates = [
        { dx: 0, dy: -(it.r + 7) },
        { dx: 0, dy: it.r + 14 },
        { dx: 0, dy: -(it.r + 20) },
        { dx: it.r + halfW + 4, dy: 3 },
        { dx: -(it.r + halfW + 4), dy: 3 },
        { dx: 0, dy: it.r + 27 },
      ]
      let chosen = candidates[0]
      for (const c of candidates) {
        const lx = Math.max(padL + halfW, Math.min(W - padR - halfW, it.cx + c.dx))
        const ly = it.cy + c.dy
        if (it.y !== null && (ly < padT + 4 || ly > plotBottom - 4)) continue
        if (it.y === null && (ly < sepY + 18 || ly > H - 6)) continue
        const box = { x0: lx - halfW, x1: lx + halfW, y0: ly - 9, y1: ly + 3 }
        const hit = boxes.some((b) => !(box.x1 < b.x0 || box.x0 > b.x1 || box.y1 < b.y0 || box.y0 > b.y1))
        if (!hit) {
          chosen = c
          break
        }
      }
      const lx = Math.max(padL + halfW, Math.min(W - padR - halfW, it.cx + chosen.dx))
      const ly = it.cy + chosen.dy
      it.labelX = lx
      it.labelY = ly
      boxes.push({ x0: lx - halfW, x1: lx + halfW, y0: ly - 9, y1: ly + 3 })
    }
    return items
  })()

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800 w-fit">
        {(
          [
            ['z_min_err', 'Z-Min Err'],
            ['descent_vz', 'Descent Speed'],
            ['sawtooth_dip', 'Sawtooth Dip'],
            ['seam_pullback', 'Pullback'],
            ['pos_mae', 'Pos MAE'],
            ['cv_actual', 'Smooth CV'],
            ['val_mse', 'Val MSE'],
          ] as const
        ).map(([k, lbl]) => (
          <button
            key={k}
            type="button"
            onClick={() => setXKey(k)}
            className={`px-2.5 py-1 rounded text-[11px] font-bold cursor-pointer ${
              xKey === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      <div className="bg-[#0b1120]/70 rounded-xl border border-slate-800 p-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto max-h-[320px] select-none">
          {/* Safe corridor highlight */}
          {xKey === 'z_min_err' && (
            <rect
              x={Math.max(padL, xOf(-15))}
              y={padT}
              width={Math.max(0, Math.min(W - padR, xOf(18)) - Math.max(padL, xOf(-15)))}
              height={plotH}
              fill="#10b981"
              opacity={0.09}
            />
          )}
          {xKey === 'sawtooth_dip' && (
            <rect
              x={padL}
              y={padT}
              width={Math.max(0, Math.min(W - padR, xOf(10)) - padL)}
              height={plotH}
              fill="#10b981"
              opacity={0.08}
            />
          )}

          {/* Horizontal Y gridlines (0..100% Real Rollout Success Rate) */}
          {[0, 25, 50, 75, 100].map((v) => {
            const y = yOf(v)
            return (
              <g key={v}>
                <line x1={padL} x2={W - padR} y1={y} y2={y} stroke={gridCol} strokeWidth={1} />
                <text x={padL - 8} y={y + 3.5} textAnchor="end" fontSize={10.5} fill={textCol} className="tabular-mono">
                  {v}%
                </text>
              </g>
            )
          })}

          {/* Vertical 0 reference line */}
          {(xKey === 'z_min_err' || xKey === 'seam_pullback') && xMin < 0 && xMax > 0 && (
            <line x1={xOf(0)} x2={xOf(0)} y1={padT} y2={plotBottom} stroke="#64748b" strokeDasharray="4 4" strokeWidth={1.1} />
          )}

          {/* X-axis tick labels strictly below plotBottom */}
          {[0, 0.2, 0.4, 0.6, 0.8, 1].map((f) => {
            const xv = xMin + (xMax - xMin) * f
            const suffix = xKey === 'sawtooth_dip' ? '%' : ''
            return (
              <g key={f}>
                <line x1={xOf(xv)} x2={xOf(xv)} y1={plotBottom} y2={plotBottom + 4} stroke={gridCol} strokeWidth={1} />
                <text
                  x={xOf(xv)}
                  y={xTickY}
                  textAnchor="middle"
                  fontSize={10}
                  fill={textCol}
                  className="tabular-mono"
                >
                  {xv.toFixed(xKey === 'val_mse' ? 3 : xKey === 'cv_actual' ? 2 : 0)}
                  {suffix}
                </text>
              </g>
            )
          })}

          {/* Dedicated footer band for evaluated models without judged real rollouts yet */}
          <rect
            x={padL}
            y={sepY}
            width={plotW}
            height={H - sepY - 6}
            rx={8}
            fill={laneBg}
            stroke={gridCol}
            strokeDasharray="3 3"
          />
          <text x={padL + 10} y={sepY + 14} fontSize={9.5} fontWeight={600} fill={textCol}>
            Evaluated offline only (not yet judged on robot)
          </text>

          {/* Points + non-overlapping labels */}
          {placed.map((p) => {
            const isSel = p.run.run_dir === selectedRunDir
            const col = colorOf(p.actionType)
            return (
              <g
                key={p.run.run_dir}
                onClick={() => onSelectRun(p.run.run_dir)}
                className="cursor-pointer"
              >
                {isSel && <circle cx={p.cx} cy={p.cy} r={p.r + 4.5} fill="none" stroke="#fbbf24" strokeWidth={2} />}
                <circle
                  cx={p.cx}
                  cy={p.cy}
                  r={p.r}
                  fill={col}
                  fillOpacity={p.y !== null ? 0.88 : 0.6}
                  stroke={theme === 'dark' ? '#0b1120' : '#ffffff'}
                  strokeWidth={1.6}
                >
                  <title>
                    {runDisplayName(p.run)} | {xKey}={p.x.toFixed(2)} | Real:{' '}
                    {p.y !== null ? `${p.y.toFixed(0)}% (n=${p.nJudged})` : 'not judged yet'}
                    {p.realVz !== null ? ` | Real Descent: ${p.realVz.toFixed(0)} mm/s` : ''}
                  </title>
                </circle>
                <text
                  x={p.labelX}
                  y={p.labelY}
                  textAnchor={p.anchor}
                  fontSize={10}
                  fontWeight={isSel ? 700 : 600}
                  fill={isSel ? '#fbbf24' : textCol}
                  className="tabular-mono"
                >
                  {runShortLabel(p.run)}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
        <span>{xLabel}</span>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-sky-400" /> state+1
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-rose-500" /> recorded
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2.5 h-2.5 rounded-full bg-emerald-500" /> inv_ctrl
          </span>
        </div>
      </div>
    </div>
  )
}

// ============================================================================
// Main EvalTab Component
// ============================================================================
export const EvalTab: React.FC<Props> = ({ theme, initialRunDir, onUseInDeploy, onToast }) => {
  const [overview, setOverview] = useState<EvalOverviewResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [selectedRunDir, setSelectedRunDir] = useState<string | null>(initialRunDir ?? null)
  const [modelTab, setModelTab] = useState<'active' | 'older'>('active')
  const [includeOlderInScatter, setIncludeOlderInScatter] = useState(false)
  const [togglingArchiveDir, setTogglingArchiveDir] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  const [filterMode, setFilterMode] = useState<'all' | 'evaluated' | 'with_rollouts'>('all')

  const [traces, setTraces] = useState<EvalTracesResponse['data'] | null>(null)
  const [tracesLoading, setTracesLoading] = useState(false)

  const [showRawConfig, setShowRawConfig] = useState(false)
  const [rawConfigText, setRawConfigText] = useState<string | null>(null)
  const [rawConfigLoading, setRawConfigLoading] = useState(false)

  interface LeaderboardCond {
    condition: string
    success: number
    partial: number
    fail: number
    total: number
    rate_pct: number
  }
  interface LeaderboardRow {
    rank: number
    model: string
    short: string
    dataset: string
    space: string
    sensors: string
    macro_success_pct: number | null
    raw_success_pct: number | null
    n_conditions: number
    n_judged: number
    n_success: number
    n_partial: number
    n_fail: number
    n_unlabelled: number
    avg_dur_normal_s: number | null
    avg_dur_retry_s: number | null
    top_failures: string[]
    conditions: LeaderboardCond[]
  }
  interface LeaderboardResponse {
    ok: boolean
    since: string
    total_judged: number
    rows: LeaderboardRow[]
  }
  const [lbScope, setLbScope] = useState<'today' | 'all'>('today')
  const [lbOpen, setLbOpen] = useState(true)
  const [leaderboard, setLeaderboard] = useState<LeaderboardResponse | null>(null)
  const [lbLoading, setLbLoading] = useState(false)
  const [lbUpdatedAt, setLbUpdatedAt] = useState<string | null>(null)
  const lbScopeRef = useRef(lbScope)
  lbScopeRef.current = lbScope

  const [evalLogs, setEvalLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [showLogs, setShowLogs] = useState(false)
  const [startingEval, setStartingEval] = useState(false)
  const evalSeqRef = useRef(0)
  const prevRunningRef = useRef(false)

  const loadLeaderboard = useCallback(async (scope: 'today' | 'all') => {
    setLbLoading(true)
    try {
      const d = new Date()
      const todayStr = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
      const q = scope === 'today' ? `?since=${todayStr}` : '?since=all'
      const res = await apiGet<LeaderboardResponse>(`/api/eval/leaderboard${q}&_t=${Date.now()}`)
      setLeaderboard(res)
      setLbUpdatedAt(new Date().toLocaleTimeString('de-DE', { hour12: false }))
    } catch {
    } finally {
      setLbLoading(false)
    }
  }, [])

  const loadOverview = useCallback(
    async (silent = false) => {
      try {
        const [res] = await Promise.all([
          apiGet<EvalOverviewResponse>('/api/eval/overview'),
          loadLeaderboard(lbScopeRef.current),
        ])
        setOverview(res)
        setSelectedRunDir((prev) => {
          if (prev && res.runs.some((r) => r.run_dir === prev)) return prev
          const firstActive = res.runs.find((r) => !r.archived)
          return firstActive?.run_dir ?? res.runs[0]?.run_dir ?? null
        })
      } catch (e) {
        if (!silent) onToast((e as Error).message, true)
      } finally {
        setLoading(false)
      }
    },
    [onToast, loadLeaderboard],
  )

  useEffect(() => {
    loadOverview()
  }, [loadOverview])

  // Fast, dedicated leaderboard auto-refresh (decoupled from heavy /api/eval/overview)
  useEffect(() => {
    void loadLeaderboard(lbScope)
    const refreshLb = () => {
      if (document.visibilityState === 'visible') {
        void loadLeaderboard(lbScope)
      }
    }
    const id = window.setInterval(refreshLb, 8000)
    window.addEventListener('focus', refreshLb)
    document.addEventListener('visibilitychange', refreshLb)
    return () => {
      window.clearInterval(id)
      window.removeEventListener('focus', refreshLb)
      document.removeEventListener('visibilitychange', refreshLb)
    }
  }, [lbScope, loadLeaderboard])

  useEffect(() => {
    if (initialRunDir) {
      setSelectedRunDir(initialRunDir)
      const match = overview?.runs.find((r) => r.run_dir === initialRunDir)
      if (match) {
        setModelTab(match.archived ? 'older' : 'active')
      }
    }
  }, [initialRunDir, overview?.runs])

  const activeRuns = useMemo(() => (overview?.runs ?? []).filter((r) => !r.archived), [overview])
  const olderRuns = useMemo(() => (overview?.runs ?? []).filter((r) => Boolean(r.archived)), [overview])
  const tabRuns = modelTab === 'active' ? activeRuns : olderRuns

  const selectedRun = useMemo(() => {
    const inTab = tabRuns.find((r) => r.run_dir === selectedRunDir)
    if (inTab) return inTab
    return tabRuns[0] ?? overview?.runs.find((r) => r.run_dir === selectedRunDir) ?? null
  }, [tabRuns, overview, selectedRunDir])

  useEffect(() => {
    let cancelled = false
    if (!selectedRun || !selectedRun.has_traces) {
      setTraces(null)
      return
    }
    setTracesLoading(true)
    apiGet<EvalTracesResponse>(`/api/eval/traces?run_dir=${encodeURIComponent(selectedRun.run_dir)}`)
      .then((res) => {
        if (!cancelled) setTraces(res.data)
      })
      .catch(() => {
        if (!cancelled) setTraces(null)
      })
      .finally(() => {
        if (!cancelled) setTracesLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedRun?.run_dir, selectedRun?.has_traces, selectedRun?.eval_summary?.evaluated_at])

  useEffect(() => {
    setShowRawConfig(false)
    setRawConfigText(null)
  }, [selectedRun?.run_dir])

  useEffect(() => {
    let cancelled = false
    if (!showRawConfig || !selectedRun || !selectedRun.has_config || rawConfigText !== null) return
    setRawConfigLoading(true)
    apiGet<{ ok: boolean; text?: string }>(`/api/eval/config?run_dir=${encodeURIComponent(selectedRun.run_dir)}`)
      .then((res) => {
        if (!cancelled) setRawConfigText(res.text ?? '')
      })
      .catch((e) => {
        if (!cancelled) {
          setRawConfigText(null)
          onToast((e as Error).message, true)
        }
      })
      .finally(() => {
        if (!cancelled) setRawConfigLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [showRawConfig, selectedRun, rawConfigText, onToast])

  const evalRunning = Boolean(overview?.eval_process?.running)
  useEffect(() => {
    let cancelled = false
    const poll = async () => {
      try {
        const [ov, logRes] = await Promise.all([
          apiGet<EvalOverviewResponse>('/api/eval/overview'),
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(
            `/api/logs/eval?since=${evalSeqRef.current}`,
          ),
        ])
        if (cancelled) return
        setOverview(ov)
        if (logRes.seq < evalSeqRef.current) {
          setEvalLogs(logRes.lines)
          evalSeqRef.current = logRes.seq
        } else if (logRes.lines.length > 0) {
          setEvalLogs((prev) => [...prev, ...logRes.lines].slice(-400))
          evalSeqRef.current = logRes.seq
        }
        if (prevRunningRef.current && !ov.eval_process?.running) {
          onToast('Offline evaluation completed')
        }
        prevRunningRef.current = Boolean(ov.eval_process?.running)
      } catch {}
    }
    if (!evalRunning && !showLogs) return
    const id = window.setInterval(poll, 1500)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [evalRunning, showLogs, onToast])

  // Continuously refresh evaluated models in the background so newly pulled ClearML runs appear automatically
  useEffect(() => {
    if (evalRunning || showLogs) return
    const refreshIfVisible = () => {
      if (document.visibilityState === 'visible') {
        void loadOverview(true)
      }
    }
    const id = window.setInterval(refreshIfVisible, 30000)
    window.addEventListener('focus', refreshIfVisible)
    document.addEventListener('visibilitychange', refreshIfVisible)
    return () => {
      window.clearInterval(id)
      window.removeEventListener('focus', refreshIfVisible)
      document.removeEventListener('visibilitychange', refreshIfVisible)
    }
  }, [evalRunning, showLogs, loadOverview])

  const triggerEval = async (runDir: string) => {
    setStartingEval(true)
    try {
      await apiPost('/api/eval/run', { run_dir: runDir, n_batches: 16, ablate_batches: 12, dryrun_episodes: 5 })
      setShowLogs(true)
      prevRunningRef.current = true
      onToast('Offline evaluation started (no hardware)')
      await loadOverview()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setStartingEval(false)
    }
  }

  const stopEval = async () => {
    try {
      await apiPost('/api/eval/stop')
      onToast('Offline evaluation stopped')
      await loadOverview()
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const toggleArchiveModel = async (run: EvalOverviewRun, nextArchived: boolean) => {
    setTogglingArchiveDir(run.run_dir)
    try {
      await apiPost('/api/eval/archive', { run_dir: run.run_dir, archived: nextArchived })
      onToast(nextArchived ? `Moved "${runDisplayName(run)}" to Older Models` : `Restored "${runDisplayName(run)}" to Active Models`)
      await loadOverview()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setTogglingArchiveDir(null)
    }
  }

  const filteredRuns = useMemo(() => {
    const q = search.trim().toLowerCase()
    return tabRuns.filter((r) => {
      if (filterMode === 'evaluated' && !r.has_eval) return false
      if (filterMode === 'with_rollouts' && !r.real_rollouts) return false
      if (
        q &&
        !runDisplayName(r).toLowerCase().includes(q) &&
        !r.run_name.toLowerCase().includes(q) &&
        !r.task_name.toLowerCase().includes(q)
      ) {
        return false
      }
      return true
    })
  }, [tabRuns, search, filterMode])

  const scatterRuns = useMemo(() => {
    if (modelTab === 'older') return olderRuns
    return includeOlderInScatter ? overview?.runs ?? [] : activeRuns
  }, [modelTab, includeOlderInScatter, overview, activeRuns, olderRuns])

  const ev = selectedRun?.eval_summary ?? null
  const gate = ev?.gate ?? null
  const rr = selectedRun?.real_rollouts ?? null
  const cl = ev?.dryrun?.closed_loop ?? null
  const ol = ev?.dryrun?.open_loop ?? null
  const selActionType = selectedRun ? runActionType(selectedRun) : null

  return (
    <div className="space-y-4">
      {/* HARDWARE ROLLOUT LEADERBOARD (Condition-Balanced Macro-Success) */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <h2 className="text-sm font-bold text-slate-100">
              Hardware Leaderboard (Makro-Success pro Bedingung)
            </h2>
            <span className="text-[11px] px-2 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-slate-300 tabular-mono">
              {leaderboard?.total_judged ?? 0} judged runs
            </span>
            {lbUpdatedAt && (
              <span className="text-[11px] text-slate-400 tabular-mono">
                Stand {lbUpdatedAt}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800">
              <button
                type="button"
                onClick={() => setLbScope('today')}
                className={`px-2 py-1 text-[11px] font-bold rounded-md cursor-pointer transition ${
                  lbScope === 'today' ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                Heute
              </button>
              <button
                type="button"
                onClick={() => setLbScope('all')}
                className={`px-2 py-1 text-[11px] font-bold rounded-md cursor-pointer transition ${
                  lbScope === 'all' ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                Alle
              </button>
            </div>
            <button
              type="button"
              disabled={lbLoading}
              onClick={() => void loadLeaderboard(lbScope)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 border border-slate-700 cursor-pointer"
              title="Leaderboard sofort neu laden"
            >
              {lbLoading ? '↻ Lädt…' : '↻ Refresh'}
            </button>
            <button
              type="button"
              onClick={() => setLbOpen((v) => !v)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
            >
              {lbOpen ? 'Einklappen' : 'Aufklappen'}
            </button>
          </div>
        </div>

        {lbOpen && (
          <div className="mt-3 overflow-x-auto">
            {!leaderboard || leaderboard.rows.length === 0 ? (
              <p className="text-xs text-slate-400 py-2">Noch keine gelabelten Rollouts im gewählten Zeitraum.</p>
            ) : (
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
                    <th className="py-1.5 pr-2">#</th>
                    <th className="py-1.5 pr-3">Modell &amp; Config</th>
                    <th className="py-1.5 pr-3 text-right">Makro-Success</th>
                    <th className="py-1.5 pr-3 text-right">Raw</th>
                    <th className="py-1.5 pr-3 text-right">Dauer (N / R)</th>
                    <th className="py-1.5 pr-3">Fehlermodi</th>
                    <th className="py-1.5">Bedingungen (Szene · Pos · Modus)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {leaderboard.rows.map((row) => {
                    const pct = row.macro_success_pct
                    const rankCls =
                      row.rank === 1
                        ? 'bg-amber-500/20 text-amber-300 border-amber-500/50'
                        : row.rank === 2
                          ? 'bg-slate-400/20 text-slate-200 border-slate-400/50'
                          : row.rank === 3
                            ? 'bg-orange-700/25 text-orange-300 border-orange-600/50'
                            : 'bg-slate-800 text-slate-400 border-slate-700'
                    const pctCls =
                      pct === null
                        ? 'text-slate-400'
                        : pct >= 90
                          ? 'text-emerald-400'
                          : pct >= 70
                            ? 'text-amber-300'
                            : 'text-rose-400'
                    return (
                      <tr key={row.model} className="hover:bg-slate-800/35">
                        <td className="py-2 pr-2 align-top">
                          <span className={`inline-block px-1.5 py-0.5 rounded border text-[11px] font-bold tabular-mono ${rankCls}`}>
                            #{row.rank}
                          </span>
                        </td>
                        <td className="py-2 pr-3 align-top">
                          <div className="font-bold text-slate-100">{row.short}</div>
                          <div className="text-[11px] text-slate-400">
                            {row.dataset} · {row.space} · {row.sensors}
                          </div>
                        </td>
                        <td className="py-2 pr-3 text-right align-top tabular-mono">
                          <span className={`text-sm font-extrabold ${pctCls}`}>
                            {pct !== null ? `${pct.toFixed(1)}%` : '—'}
                          </span>
                          <div className="text-[10px] text-slate-500">{row.n_conditions} Bed.</div>
                        </td>
                        <td className="py-2 pr-3 text-right align-top tabular-mono text-slate-300">
                          {row.n_success}/{row.n_judged}
                          {row.n_partial > 0 && <span className="text-amber-400"> (+{row.n_partial}p)</span>}
                          {row.n_unlabelled > 0 && (
                            <div className="text-[10px] text-amber-300">{row.n_unlabelled} unlab.</div>
                          )}
                        </td>
                        <td className="py-2 pr-3 text-right align-top tabular-mono text-slate-300">
                          {row.avg_dur_normal_s !== null ? `${row.avg_dur_normal_s}s` : '—'} /{' '}
                          {row.avg_dur_retry_s !== null ? `${row.avg_dur_retry_s}s` : '—'}
                        </td>
                        <td className="py-2 pr-3 align-top">
                          {row.top_failures.length > 0 ? (
                            <div className="flex flex-wrap gap-1">
                              {row.top_failures.map((f) => (
                                <span
                                  key={f}
                                  className="px-1.5 py-0.5 rounded bg-rose-950/70 border border-rose-700/50 text-rose-200 text-[10px] font-mono"
                                >
                                  {f}
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="text-[11px] text-emerald-400/80">keine</span>
                          )}
                        </td>
                        <td className="py-2 align-top">
                          <div className="flex flex-wrap gap-1">
                            {row.conditions.map((c) => {
                              const cCls =
                                c.rate_pct >= 90
                                  ? 'bg-emerald-950/70 border-emerald-700/60 text-emerald-200'
                                  : c.rate_pct >= 50
                                    ? 'bg-amber-950/70 border-amber-700/60 text-amber-200'
                                    : 'bg-rose-950/70 border-rose-700/60 text-rose-200'
                              const shortCond = c.condition
                                .replace('/a_saeule', ' AS')
                                .replace('/b_saeule', ' BS')
                                .replace('/heckleuchte', ' HL')
                                .replace(' · L', ' L')
                                .replace(' · P', ' P')
                                .replace(' · Normal', ' N')
                                .replace(' · Retry', ' R')
                              return (
                                <span
                                  key={c.condition}
                                  title={`${c.condition}: ${c.success}/${c.total} (${c.rate_pct}%)`}
                                  className={`px-1.5 py-0.5 rounded border text-[10px] tabular-mono ${cCls}`}
                                >
                                  {shortCond}: {c.success}/{c.total}
                                </span>
                              )
                            })}
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      {/* LEFT SIDEBAR: Model Selector */}
      <aside className="lg:col-span-3 space-y-3">
        <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-3.5 shadow-lg space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-slate-100">
                {modelTab === 'active' ? `Active Models (${activeRuns.length})` : `Older Models (${olderRuns.length})`}
              </h2>
              <p className="text-[11px] text-slate-400">
                {overview?.n_evaluated ?? 0} evaluated · {overview?.n_with_real_rollouts ?? 0} with rollouts
              </p>
            </div>
            <button
              type="button"
              onClick={() => void loadOverview(false)}
              className="px-2 py-1 rounded-lg text-[11px] font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
            >
              Reload
            </button>
          </div>

          {/* Primary bucket tabs: Active vs Older Models */}
          <div className="grid grid-cols-2 gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
            <button
              type="button"
              onClick={() => {
                setModelTab('active')
                if (activeRuns.length && !activeRuns.some((r) => r.run_dir === selectedRunDir)) {
                  setSelectedRunDir(activeRuns[0].run_dir)
                }
              }}
              className={`py-1.5 px-2 rounded-lg text-[11px] font-bold transition cursor-pointer ${
                modelTab === 'active'
                  ? 'bg-sky-600 text-white shadow'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Active ({activeRuns.length})
            </button>
            <button
              type="button"
              onClick={() => {
                setModelTab('older')
                if (olderRuns.length && !olderRuns.some((r) => r.run_dir === selectedRunDir)) {
                  setSelectedRunDir(olderRuns[0].run_dir)
                }
              }}
              className={`py-1.5 px-2 rounded-lg text-[11px] font-bold transition cursor-pointer ${
                modelTab === 'older'
                  ? 'bg-amber-600 text-white shadow'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Older Models ({olderRuns.length})
            </button>
          </div>

          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter models…"
            className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-100"
          />

          <div className="grid grid-cols-3 gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800">
            {(
              [
                ['all', 'All'],
                ['evaluated', 'Evaluated'],
                ['with_rollouts', 'Real'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setFilterMode(k)}
                className={`py-1 rounded text-[11px] font-bold cursor-pointer ${
                  filterMode === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="space-y-1.5 max-h-[640px] overflow-y-auto pr-1">
            {loading && <div className="text-xs text-slate-400 py-6 text-center">Loading models…</div>}
            {!loading && filteredRuns.length === 0 && (
              <div className="text-xs text-slate-400 py-6 text-center px-2">
                {modelTab === 'older'
                  ? 'No models in Older Models yet. Use "Move to Older" on any model to archive it here.'
                  : 'No models match this filter.'}
              </div>
            )}
            {!loading &&
              filteredRuns.map((r) => {
                const active = selectedRun?.run_dir === r.run_dir
                const g = r.eval_summary?.gate?.status ?? null
                const at = runActionType(r)
                const atBadge = actionTypeBadge(at)
                const real = r.real_rollouts
                const srPct =
                  real && real.n_judged > 0 && real.success_rate !== null
                    ? `${Math.round(real.success_rate * 100)}%`
                    : null
                const isBusyArchive = togglingArchiveDir === r.run_dir
                const pinTag = r.pinned_name?.match(/^\[Aktiv\s*·\s*([^\]]+)\]/)?.[1] ?? null

                return (
                  <div
                    key={r.run_dir}
                    role="button"
                    tabIndex={0}
                    onClick={() => setSelectedRunDir(r.run_dir)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        setSelectedRunDir(r.run_dir)
                      }
                    }}
                    title={r.pinned_description || r.run_name}
                    className={`w-full text-left p-2.5 rounded-xl border transition cursor-pointer ${
                      active
                        ? 'bg-sky-950/50 border-sky-500 shadow-[0_0_0_1px_rgba(56,189,248,0.35)]'
                        : 'bg-[#0b1120]/75 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="text-xs font-bold text-slate-100 truncate">{runDisplayName(r)}</span>
                      <span className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-extrabold border shrink-0 ${gatePillClass(g)}`}>
                        {g ?? 'OPEN'}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-1 mt-1.5">
                      <div className="flex flex-wrap items-center gap-1">
                        {pinTag && (
                          <span className="px-1.5 py-0.5 rounded text-[9.5px] font-extrabold border bg-sky-950/80 border-sky-600/70 text-sky-300">
                            {pinTag}
                          </span>
                        )}
                        {at && (
                          <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold border ${atBadge.cls}`}>
                            {atBadge.label}
                          </span>
                        )}
                        <span className="px-1.5 py-0.5 rounded text-[9.5px] font-bold border bg-slate-900 border-slate-700 text-slate-300">
                          {r.suggested_mode === 'deploy_relative' ? 'REL' : 'ABS'}
                        </span>
                        {real && (
                          <span
                            className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold border tabular-mono ${
                              srPct !== null && (real.success_rate ?? 0) >= 0.7
                                ? 'bg-emerald-950/70 border-emerald-600/60 text-emerald-300'
                                : srPct !== null && (real.success_rate ?? 0) < 0.35
                                ? 'bg-red-950/70 border-red-600/60 text-red-300'
                                : 'bg-amber-950/70 border-amber-600/60 text-amber-300'
                            }`}
                          >
                            Real {real.n_judged > 0 ? `${real.n_success}/${real.n_judged}` : `${real.n_rollouts}×`}
                          </span>
                        )}
                      </div>
                      <button
                        type="button"
                        disabled={isBusyArchive}
                        onClick={(e) => {
                          e.stopPropagation()
                          toggleArchiveModel(r, !r.archived)
                        }}
                        title={r.archived ? 'Restore to Active Models' : 'Move to Older Models'}
                        className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold border transition cursor-pointer disabled:opacity-50 ${
                          r.archived
                            ? 'bg-emerald-950/70 border-emerald-600/60 text-emerald-300 hover:bg-emerald-900/70'
                            : 'bg-slate-900/90 border-slate-700 text-slate-400 hover:text-amber-300 hover:border-amber-500/60'
                        }`}
                      >
                        {r.archived ? '← Active' : '→ Older'}
                      </button>
                    </div>

                    {r.eval_summary && (
                      <div className="flex items-center justify-between text-[10px] text-slate-400 tabular-mono mt-1.5">
                        <span>Pos {fmtNum(r.eval_summary.best_pos_mae_mm, 1, 'mm')}</span>
                        <span>Z_err {fmtSigned(r.eval_summary.dryrun?.closed_loop?.z_min_err_p50_mm, 1, 'mm')}</span>
                      </div>
                    )}
                  </div>
                )
              })}
          </div>
        </div>

        {(evalRunning || evalLogs.length > 0) && (
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-3 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-200">
                {evalRunning ? 'Evaluation Running…' : 'Last Eval Log'}
              </span>
              <div className="flex items-center gap-1.5">
                {evalRunning && (
                  <button
                    type="button"
                    onClick={stopEval}
                    className="px-2 py-0.5 rounded text-[10px] font-bold bg-red-600 text-white cursor-pointer"
                  >
                    Stop
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setShowLogs((s) => !s)}
                  className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 cursor-pointer"
                >
                  {showLogs ? 'Hide' : 'Logs'}
                </button>
              </div>
            </div>
            {showLogs && (
              <div className="bg-[#090e1a] border border-slate-800 rounded-lg p-2 max-h-48 overflow-y-auto text-[10px] tabular-mono text-slate-300 space-y-0.5">
                {evalLogs.slice(-60).map((l) => (
                  <div key={l.id} className="whitespace-pre-wrap break-all">
                    {l.line}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </aside>

      {/* RIGHT MAIN AREA */}
      <section className="lg:col-span-9 space-y-4">
        {!selectedRun ? (
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-10 text-center text-sm text-slate-400">
            Select a model on the left.
          </div>
        ) : (
          <>
            {/* Header Bar */}
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-base font-extrabold text-slate-100 truncate">{runDisplayName(selectedRun)}</h2>
                  {selectedRun.archived && (
                    <span className="px-2 py-0.5 rounded-full text-[11px] font-bold border bg-amber-950/70 border-amber-500/60 text-amber-300">
                      OLDER
                    </span>
                  )}
                  <span className={`px-2.5 py-0.5 rounded-full text-xs font-extrabold border ${gatePillClass(gate?.status)}`}>
                    {gate ? `GATE: ${gate.status}` : 'NOT EVALUATED'}
                  </span>
                  {selActionType && (
                    <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${actionTypeBadge(selActionType).cls}`}>
                      {actionTypeBadge(selActionType).label}
                    </span>
                  )}
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-bold border bg-slate-900 border-slate-700 text-slate-300">
                    {ev ? (ev.is_relative ? 'RELATIVE' : 'ABSOLUTE') : selectedRun.suggested_mode === 'deploy_relative' ? 'RELATIVE' : 'ABSOLUTE'}
                  </span>
                  {ev && (
                    <span className="text-[11px] text-slate-400 tabular-mono">
                      To={ev.n_obs_steps ?? '?'} · Ta={ev.n_action_steps ?? '?'} · H={ev.horizon ?? '?'}
                    </span>
                  )}
                </div>
                <div className="text-[11px] text-slate-300 tabular-mono mt-1 truncate" title={selectedRun.run_name}>
                  {selectedRun.run_name}
                </div>
                <div className="text-[11px] text-slate-400 tabular-mono mt-0.5 truncate">
                  {ev?.best_ckpt ? `Best: ${ev.best_ckpt} (Ep ${ev.best_epoch})` : 'No checkpoint evaluated'}
                  {ev?.evaluated_at ? ` · Eval: ${ev.evaluated_at}` : ''}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <button
                  type="button"
                  disabled={togglingArchiveDir === selectedRun.run_dir}
                  onClick={() => toggleArchiveModel(selectedRun, !selectedRun.archived)}
                  className={`px-3 py-2 rounded-xl text-xs font-bold border cursor-pointer disabled:opacity-50 ${
                    selectedRun.archived
                      ? 'bg-emerald-950/70 hover:bg-emerald-900/70 text-emerald-200 border-emerald-600/60'
                      : 'bg-slate-900 hover:bg-slate-800 text-amber-300 border-slate-700 hover:border-amber-500/60'
                  }`}
                >
                  {selectedRun.archived ? '← Restore to Active' : '→ Move to Older'}
                </button>
                <button
                  type="button"
                  disabled={evalRunning || startingEval}
                  onClick={() => triggerEval(selectedRun.run_dir)}
                  className="px-3 py-2 rounded-xl text-xs font-bold bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white shadow cursor-pointer"
                >
                  {evalRunning ? 'Running Eval…' : selectedRun.has_eval ? 'Re-Run Offline Eval' : 'Run Offline Eval'}
                </button>
                <button
                  type="button"
                  onClick={() => onUseInDeploy(selectedRun)}
                  className="px-3 py-2 rounded-xl text-xs font-bold bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 cursor-pointer"
                >
                  Load in Deploy →
                </button>
              </div>
            </div>

            {selectedRun.pinned_description && (
              <div className="bg-sky-950/35 border border-sky-700/60 rounded-xl px-3.5 py-2.5 text-xs text-sky-100 leading-relaxed">
                <span className="font-extrabold text-sky-300 mr-1.5">
                  {selectedRun.pinned_name?.match(/^\[([^\]]+)\]/)?.[1] ?? 'Test-Plan'}:
                </span>
                {selectedRun.pinned_description}
              </div>
            )}

            {/* Training Configuration Card */}
            {selectedRun.config_details && (() => {
              const cd = selectedRun.config_details!
              const arch = cd.architecture
              const vis = cd.vision
              const ds = cd.dataset
              const tr = cd.training
              const extras = cd.extra_flags ?? []
              return (
                <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                        Training Configuration
                      </h3>
                      {cd.clearml?.task_id && (
                        <span
                          className="px-2 py-0.5 rounded-md text-[10px] font-bold tabular-mono bg-indigo-950/70 border border-indigo-600/50 text-indigo-300"
                          title={`ClearML Task ${cd.clearml.task_id}`}
                        >
                          ClearML {cd.clearml.task_id.slice(0, 8)}
                        </span>
                      )}
                      {cd.task_name && (
                        <span className="text-[11px] text-slate-400 tabular-mono">{cd.task_name}</span>
                      )}
                    </div>
                    {selectedRun.has_config && (
                      <div className="flex items-center gap-1.5">
                        {showRawConfig && rawConfigText && (
                          <button
                            type="button"
                            onClick={() => {
                              navigator.clipboard?.writeText(rawConfigText).then(
                                () => onToast('Copied .hydra/config.yaml'),
                                () => onToast('Copy failed', true),
                              )
                            }}
                            className="px-2 py-1 rounded-lg text-[10.5px] font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
                          >
                            Copy YAML
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setShowRawConfig((v) => !v)}
                          className="px-2.5 py-1 rounded-lg text-[10.5px] font-bold bg-slate-900 hover:bg-slate-800 text-sky-300 border border-slate-700 cursor-pointer"
                        >
                          {showRawConfig ? 'Hide Raw YAML' : 'Show Raw .hydra/config.yaml'}
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2.5 text-[11px]">
                    {/* Architecture */}
                    <div className="rounded-xl bg-[#0b1120]/80 border border-slate-800 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Architecture</div>
                      <div className="text-slate-200 tabular-mono">
                        DiTX {arch?.n_layer ?? '?'}L · {arch?.n_head ?? '?'}H · d={arch?.n_emb ?? '?'}
                      </div>
                      <div className="text-slate-400 tabular-mono">
                        To={arch?.n_obs_steps ?? '?'} · Ta={arch?.n_action_steps ?? '?'} · H={arch?.horizon ?? '?'} · steps={arch?.num_inference_steps ?? '?'}
                      </div>
                      <div className="text-slate-400 tabular-mono">
                        hist={String(arch?.state_history ?? false)} · pdrop={arch?.proprio_dropout_prob ?? '–'} · pc={String(arch?.pc_conditioned ?? false)}
                      </div>
                    </div>

                    {/* Vision & Aug */}
                    <div className="rounded-xl bg-[#0b1120]/80 border border-slate-800 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Vision &amp; Aug</div>
                      <div className="text-slate-200 tabular-mono truncate" title={vis?.rgb_model ?? ''}>
                        {vis?.rgb_encoder_type ?? '–'} {vis?.rgb_frozen ? '(frozen)' : '(trainable)'}
                      </div>
                      <div className="text-slate-400 tabular-mono truncate" title={vis?.color_jitter ?? 'none'}>
                        Jitter: {vis?.color_jitter ?? 'off'}
                      </div>
                      <div className="text-slate-400 tabular-mono">
                        Crop: {vis?.random_crop_ratio ?? 'off'} · Keys: {(vis?.rgb_keys ?? []).join(', ') || 'none'}
                      </div>
                    </div>

                    {/* Dataset & Training */}
                    <div className="rounded-xl bg-[#0b1120]/80 border border-slate-800 p-2.5 space-y-1">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Dataset &amp; Training</div>
                      <div className="text-slate-200 tabular-mono truncate" title={ds?.zarr_name ?? ''}>
                        {ds?.class ?? '–'} · height={ds?.height_mode ?? 'none'}
                      </div>
                      <div className="text-slate-400 tabular-mono">
                        ep={tr?.num_epochs ?? '?'} · bs={tr?.batch_size ?? '?'} · lr={tr?.lr ?? '?'} · seed={tr?.seed ?? '?'}
                      </div>
                      <div className="text-slate-400 tabular-mono">
                        val={ds?.val_ratio ?? '?'} · max_ep={ds?.max_train_episodes ?? 'all'} · noise={String(ds?.noise_aug ?? false)}
                      </div>
                    </div>

                    {/* Extra / Experimental Flags */}
                    <div className="rounded-xl bg-[#0b1120]/80 border border-slate-800 p-2.5 space-y-1.5">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                        Extensions &amp; Extra Flags
                      </div>
                      {extras.length === 0 ? (
                        <div className="text-slate-500 italic">Standard baseline config (no extra flags)</div>
                      ) : (
                        <div className="flex flex-wrap gap-1">
                          {extras.map((f, idx) => (
                            <span
                              key={`${f.scope}-${f.key}-${idx}`}
                              className="px-1.5 py-0.5 rounded bg-sky-950/70 border border-sky-700/50 text-sky-200 text-[10px] tabular-mono"
                              title={`${f.scope}.${f.key} = ${f.value}`}
                            >
                              {f.key}={f.value}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {showRawConfig && (
                    <div className="bg-[#090e1a] border border-slate-800 rounded-xl p-3 max-h-80 overflow-y-auto">
                      {rawConfigLoading ? (
                        <div className="text-xs text-slate-400">Loading .hydra/config.yaml…</div>
                      ) : (
                        <pre className="text-[10.5px] leading-relaxed text-slate-300 tabular-mono whitespace-pre-wrap break-all">
                          {rawConfigText || 'No config available.'}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              )
            })()}

            {/* TOP ROW: 4 Rollout Gate Tiles + Paired Real Hardware Rollouts Card */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              {/* 4 Gate Tiles */}
              <div className="xl:col-span-8 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                    Pre-Rollout Gate (Offline Hardware-Free Check)
                  </h3>
                  {ev?.elapsed_sec && (
                    <span className="text-[11px] text-slate-500 tabular-mono">Runtime {ev.elapsed_sec.toFixed(0)}s</span>
                  )}
                </div>

                {!ev ? (
                  <div className="py-6 text-center space-y-2">
                    <p className="text-xs text-slate-400">
                      No `eval_summary.json` found for this model yet. Click "Run Offline Eval" above to execute all 5 check modules.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                      {/* Safety */}
                      <div className={`rounded-xl border p-3 ${gateTileBg(gate?.tiles.safety)}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-bold text-slate-300">Safety</span>
                          <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-extrabold border ${gatePillClass(gate?.tiles.safety)}`}>
                            {gate?.tiles.safety ?? '–'}
                          </span>
                        </div>
                        <div className="text-lg font-extrabold text-slate-100 tabular-mono mt-1.5">
                          {fmtSigned(cl?.z_min_err_p50_mm, 1, ' mm')}
                        </div>
                        <div className="text-[10px] text-slate-400 tabular-mono mt-0.5">
                          OL: {fmtSigned(ol?.z_min_err_min_mm, 1, 'mm')} · WS: {cl?.workspace_violations ?? 0}
                        </div>
                      </div>

                      {/* Smoothness */}
                      <div className={`rounded-xl border p-3 ${gateTileBg(gate?.tiles.smoothness)}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-bold text-slate-300">Smoothness</span>
                          <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-extrabold border ${gatePillClass(gate?.tiles.smoothness)}`}>
                            {gate?.tiles.smoothness ?? '–'}
                          </span>
                        </div>
                        <div className="text-lg font-extrabold text-slate-100 tabular-mono mt-1.5">
                          {cl?.sawtooth_dip_pct !== null && cl?.sawtooth_dip_pct !== undefined
                            ? `${Math.max(0, cl.sawtooth_dip_pct).toFixed(0)}% dip`
                            : fmtSigned(cl?.seam_pullback_p50_mm, 1, ' mm')}
                        </div>
                        <div className="text-[10px] text-slate-400 tabular-mono mt-0.5">
                          PB {fmtSigned(cl?.seam_pullback_p50_mm, 1, 'mm')} · Desc {fmtNum(cl?.descent_vz_mms, 0, 'mm/s')}
                        </div>
                      </div>

                      {/* Accuracy */}
                      <div className={`rounded-xl border p-3 ${gateTileBg(gate?.tiles.accuracy)}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-bold text-slate-300">Accuracy</span>
                          <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-extrabold border ${gatePillClass(gate?.tiles.accuracy)}`}>
                            {gate?.tiles.accuracy ?? '–'}
                          </span>
                        </div>
                        <div className="text-lg font-extrabold text-slate-100 tabular-mono mt-1.5">
                          {fmtNum(ev.best_pos_mae_mm, 1, ' mm')}
                        </div>
                        <div className="text-[10px] text-slate-400 tabular-mono mt-0.5">
                          Hand {fmtNum(ev.best_hand_mae_deg, 1, '°')} · Std {fmtNum(ev.sample_consistency?.seed_std_pos_mean_mm, 1, 'mm')}
                        </div>
                      </div>

                      {/* Latency */}
                      <div className={`rounded-xl border p-3 ${gateTileBg(gate?.tiles.latency)}`}>
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-bold text-slate-300">Latency</span>
                          <span className={`px-1.5 py-0.5 rounded text-[9.5px] font-extrabold border ${gatePillClass(gate?.tiles.latency)}`}>
                            {gate?.tiles.latency ?? '–'}
                          </span>
                        </div>
                        <div className="text-lg font-extrabold text-slate-100 tabular-mono mt-1.5">
                          {fmtNum(ev.latency?.infer_p50_ms, 0, ' ms')}
                        </div>
                        <div className="text-[10px] text-slate-400 tabular-mono mt-0.5">
                          p95 {fmtNum(ev.latency?.infer_p95_ms, 0, 'ms')} ·{' '}
                          {ev.latency?.infer_p50_ms !== null && ev.latency?.infer_p50_ms !== undefined
                            ? `${Math.round((ev.latency.infer_p50_ms / 800) * 100)}% budget`
                            : '–'}
                        </div>
                      </div>
                    </div>

                    {gate?.reasons && gate.reasons.length > 0 && (
                      <div
                        className={`rounded-xl border px-3 py-2 text-xs space-y-0.5 ${
                          gate.status === 'FAIL'
                            ? 'bg-red-950/35 border-red-600/50 text-red-200'
                            : 'bg-amber-950/30 border-amber-500/50 text-amber-200'
                        }`}
                      >
                        {gate.reasons.map((r, i) => (
                          <div key={i}>• {r}</div>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Paired Real Hardware Rollouts Card */}
              <div className="xl:col-span-4 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg flex flex-col justify-between space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                    Real Hardware Rollouts
                  </h3>
                  {rr && (
                    <span className="text-[10px] text-slate-400 tabular-mono">
                      {rr.groups.length} {rr.groups.length === 1 ? 'group' : 'groups'}
                    </span>
                  )}
                </div>

                {!rr ? (
                  <div className="flex-1 flex flex-col items-center justify-center text-center py-4 space-y-1">
                    <div className="text-xs font-semibold text-slate-300">No real rollouts yet</div>
                    <div className="text-[11px] text-slate-500">
                      Once tested with `log_rollout.py` and labelled, real results automatically appear here.
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="flex items-center gap-3">
                      <div
                        className={`w-16 h-16 rounded-2xl border flex flex-col items-center justify-center shrink-0 ${
                          rr.success_rate === null
                            ? 'bg-slate-900 border-slate-700 text-slate-300'
                            : rr.success_rate >= 0.7
                            ? 'bg-emerald-950/60 border-emerald-500/70 text-emerald-300'
                            : rr.success_rate >= 0.35
                            ? 'bg-amber-950/60 border-amber-500/70 text-amber-300'
                            : 'bg-red-950/60 border-red-500/70 text-red-300'
                        }`}
                      >
                        <span className="text-lg font-extrabold tabular-mono">
                          {rr.success_rate !== null ? `${Math.round(rr.success_rate * 100)}%` : '–'}
                        </span>
                        <span className="text-[9.5px] opacity-80 tabular-mono">
                          {rr.n_judged > 0 ? `${rr.n_success}/${rr.n_judged}` : `${rr.n_rollouts} open`}
                        </span>
                      </div>
                      <div className="space-y-1 text-xs min-w-0">
                        <div className="flex flex-wrap gap-1.5 tabular-mono text-[11px]">
                          <span className="text-emerald-400 font-bold">{rr.n_success} ✓</span>
                          {rr.n_partial > 0 && <span className="text-amber-400 font-bold">{rr.n_partial} ~</span>}
                          <span className="text-red-400 font-bold">{rr.n_fail} ✕</span>
                          {rr.n_unlabelled > 0 && <span className="text-slate-400">{rr.n_unlabelled} open</span>}
                        </div>
                        <div className="flex flex-wrap gap-1">
                          {Object.entries(rr.failure_modes)
                            .sort((a, b) => b[1] - a[1])
                            .slice(0, 3)
                            .map(([fm, cnt]) => (
                              <span
                                key={fm}
                                className="px-1.5 py-0.5 rounded bg-red-950/50 border border-red-800/60 text-red-300 text-[10px] tabular-mono"
                              >
                                {fm}: {cnt}
                              </span>
                            ))}
                        </div>
                        {(rr.descent_vz_mms !== null && rr.descent_vz_mms !== undefined) && (
                          <div className="text-[10px] text-sky-300 tabular-mono">
                            Descent: {rr.descent_vz_mms.toFixed(0)} mm/s ({fmtNum(rr.descent_time_s, 1, 's')})
                            {cl?.descent_vz_mms !== null && cl?.descent_vz_mms !== undefined
                              ? ` · Sim ${cl.descent_vz_mms.toFixed(0)}`
                              : ''}
                          </div>
                        )}
                        {(rr.behavior_means.smoothness !== null || rr.behavior_means.accuracy !== null) && (
                          <div className="text-[10px] text-slate-400 tabular-mono">
                            Smooth: {fmtNum(rr.behavior_means.smoothness, 1)}/2 · Acc: {fmtNum(rr.behavior_means.accuracy, 1)}/2
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="text-[10px] text-slate-500 tabular-mono truncate" title={rr.groups.join(', ')}>
                      Groups: {rr.groups.join(', ')}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* DRTC/RTC + FZI Dry-Run Trajectory Overlay */}
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-2">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">DRTC/RTC + FZI Plant Dry-Run (Held-Out Val Episodes)</h3>
                  <p className="text-[11px] text-slate-400">
                    Checks floor overshoot (Z-min), chunk seam pullback, and start-stop speed dips before robot deployment
                  </p>
                </div>
              </div>
              <DryRunTrajectoryChart traces={traces} loading={tracesLoading} theme={theme} />
            </div>

            {/* 2-Column Visual Charts: Epoch Sweep + Modality Sensitivity */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
              <div className="xl:col-span-7 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-2">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">Checkpoint Epoch Sweep</h3>
                  <p className="text-[11px] text-slate-400">
                    Physical accuracy across saved epochs including task phases and robot-tested checkpoints
                  </p>
                </div>
                <EpochSweepChart
                  rows={ev?.checkpoints ?? []}
                  bestEpoch={ev?.best_epoch ?? null}
                  realByCkpt={rr?.by_ckpt}
                  theme={theme}
                />
              </div>

              <div className="xl:col-span-5 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-2">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">Modality Sensitivity</h3>
                  <p className="text-[11px] text-slate-400">
                    Error ratio under corrupted input (1.0× = model ignores this modality)
                  </p>
                </div>
                <ModalityAblationChart ablation={ev?.modality_ablation_on_best ?? {}} />
              </div>
            </div>

            {/* Cross-Model Offline <-> Real Correlation Scatter */}
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-2">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">Model Comparison: Offline Metric ↔ Real Rollout Success Rate</h3>
                  <p className="text-[11px] text-slate-400">
                    Click any point to inspect that model · green band = safe Z corridor (-15..+18 mm)
                  </p>
                </div>
                {modelTab === 'active' && olderRuns.length > 0 && (
                  <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={includeOlderInScatter}
                      onChange={(e) => setIncludeOlderInScatter(e.target.checked)}
                      className="accent-amber-500"
                    />
                    Include Older ({olderRuns.length})
                  </label>
                )}
              </div>
              <OfflineRealScatterChart
                runs={scatterRuns}
                selectedRunDir={selectedRun.run_dir}
                onSelectRun={(rd) => {
                  const target = overview?.runs.find((r) => r.run_dir === rd)
                  if (target) setModelTab(target.archived ? 'older' : 'active')
                  setSelectedRunDir(rd)
                }}
                theme={theme}
              />
            </div>
          </>
        )}
      </section>
      </div>
    </div>
  )
}
