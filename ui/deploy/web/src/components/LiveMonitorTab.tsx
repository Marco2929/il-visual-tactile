import React, { useState } from 'react'
import { apiPost } from '../api'
import {
  AppStateResponse,
  ConfigResponse,
  DeployFormState,
  PositionOpt,
} from '../types'
import { ClassifierChart, EePoseChart, ProgressChart } from './CanvasPlots'

const HERO_CLASSES: Record<string, string> = {
  none: 'from-slate-800 to-slate-900 border-slate-700',
  0: 'from-blue-600 to-blue-950 border-blue-400/70',
  1: 'from-amber-600 to-amber-950 border-amber-400/70',
  2: 'from-emerald-600 to-emerald-950 border-emerald-400/70',
  3: 'from-red-600 to-red-950 border-red-400/70',
}

const ACCENT_HEX: Record<number, string> = {
  0: '#3b82f6',
  1: '#f59e0b',
  2: '#22c55e',
  3: '#ef4444',
}

const STATE_NAMES = ['APPROACH', 'PINCH_CONTACT', 'LIFT_SUCCESS', 'MISS_OR_LOST']

function camBadge(src: string | undefined): { label: string; cls: string } {
  if (src === 'MOCK') return { label: 'MOCK STREAM', cls: 'bg-amber-950/80 border-amber-500/70 text-amber-200' }
  if (src === 'LIVE') return { label: 'LIVE STREAM', cls: 'bg-emerald-950/80 border-emerald-500/70 text-emerald-200' }
  if (src === 'STALE') return { label: 'STALE', cls: 'bg-slate-800 border-slate-600 text-slate-300' }
  return { label: 'NO SIGNAL', cls: 'bg-slate-900 border-slate-700 text-slate-400' }
}

interface Props {
  appState: AppStateResponse | null
  config: ConfigResponse | null
  deployForm: DeployFormState
  onUpdateForm: (patch: Partial<DeployFormState>) => void
  onUpdatePreset?: (patch: Partial<{ boxhoehe: string | null; bauteil: string | null; position: string | null; folienlage: string | null; notes: string }>) => void
  onStopGate: () => Promise<void>
  camTick: number
  policyLogs: Array<{ id: number; t: number; line: string }>
  loggerLogs: Array<{ id: number; t: number; line: string }>
  onToast: (msg: string, isErr?: boolean) => void
  theme?: 'dark' | 'light'
}

export const LiveMonitorTab: React.FC<Props> = ({
  appState,
  config,
  deployForm,
  onUpdateForm,
  onUpdatePreset,
  onStopGate,
  camTick,
  policyLogs,
  loggerLogs,
  onToast,
  theme = 'dark',
}) => {
  const [autoLogger, setAutoLogger] = useState(true)
  const [gateBusy, setGateBusy] = useState(false)
  const [showLogs, setShowLogs] = useState(false)
  const [logTab, setLogTab] = useState<'policy' | 'logger'>('policy')

  const preset = appState?.preset ?? config?.preset
  const pos = (preset?.position || 'P1').toUpperCase()
  const height = (preset?.boxhoehe || 'mitte').toLowerCase()
  const setPos = (next: string) => onUpdatePreset?.({ position: next })
  const setHeight = (next: string) => onUpdatePreset?.({ boxhoehe: next })

  const ros = appState?.ros
  const cur = ros?.latest
  const sid = cur?.state_id ?? null
  const heroCls = sid !== null && HERO_CLASSES[String(sid)] ? HERO_CLASSES[String(sid)] : HERO_CLASSES.none
  const prog = (cur?.progress ?? 0) * 100
  const probs = cur?.probs ?? [0, 0, 0, 0]
  const th = cur?.gate_threshold ?? 0.75
  const cons = cur?.consecutive ?? 0
  const pat = cur?.patience ?? 3

  const ee = ros?.ee_latest
  const eeBorder = sid !== null && ACCENT_HEX[sid] ? ACCENT_HEX[sid] : '#23324d'
  const wristB = camBadge(ros?.cameras?.wrist?.source)
  const frontB = camBadge(ros?.cameras?.front?.source)
  const custSrc = ros?.cameras?.customer?.source
  const custB = custSrc === 'WAITING' || custSrc === 'STALE' || !custSrc
    ? { label: 'OFFLINE', cls: 'bg-slate-900/80 border-slate-600/70 text-slate-400' }
    : camBadge(custSrc)

  const handleGateStart = async (direct = false) => {
    setGateBusy(true)
    try {
      await apiPost('/api/gate/start', {
        direct,
        position: pos,
        height,
        boxhoehe: height,
        bauteil: preset?.bauteil || null,
        folienlage: preset?.folienlage || null,
        notes: deployForm.loggerNotes,
        auto_start_logger: autoLogger,
        logger_cfg: {
          ckpt: deployForm.ckptFile || 'unknown',
          label: deployForm.loggerLabel || deployForm.ckptFile || 'rollout',
          run_dir: deployForm.runDir,
          inference_steps: deployForm.inferenceSteps,
          notes: deployForm.loggerNotes,
          bag_wrist: deployForm.loggerBagWrist,
          log_pc: deployForm.loggerLogPc,
          customer_clip: deployForm.loggerCustomerClip,
        },
      })
      onToast(direct ? 'Direct /policy_gate = true sent' : `Rollout Gate: Arm → ${pos}/${height} & Hand → 0.0`)
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setGateBusy(false)
    }
  }

  const handleResetCharts = async () => {
    try {
      await apiPost('/api/telemetry/reset')
    } catch {}
  }

  const handleQuickMock = async () => {
    try {
      await apiPost('/api/policy/start', {
        mode: 'mock',
        episode: deployForm.mockEpisode,
        store: deployForm.mockStore,
        hz: deployForm.mockHz,
        loop: true,
        progress_checkpoint: deployForm.progressCheckpoint,
        progress_threshold: deployForm.progressThreshold,
        ema_alpha: deployForm.emaAlpha,
      })
      onToast(`Mock Replay started (Episode ${deployForm.mockEpisode}, Loop)`)
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const positions: PositionOpt[] = config?.positions ?? [
    { code: 'P1', label: 'Mitte' },
    { code: 'P2', label: 'vorne links' },
    { code: 'P3', label: 'vorne rechts' },
    { code: 'P4', label: 'hinten links' },
    { code: 'P5', label: 'hinten rechts' },
  ]

  const gateState = ros?.gate?.status || 'idle'
  const handErrCode = ros?.hand?.error_code ?? 0
  const handDisconnected = ros?.hand?.connected === false
  const handStale = ros?.hand?.age_s != null && ros.hand.age_s > 3.0
  const handMaxTemp = ros?.hand?.max_temp_c ?? null
  const gateErr = gateState === 'error'
  const alertMessage = handErrCode > 0
    ? `TESOLLO HAND ERROR ${handErrCode} — Hand reagiert nicht! Bitte Hand neu starten / power-cyclen.`
    : handDisconnected
      ? 'TESOLLO HAND DISCONNECTED — Verbindung verloren!'
      : gateErr
        ? ros?.gate?.detail || 'Rollout Gate Error'
        : null

  return (
    <div className="space-y-4">
      {alertMessage && (
        <div className="rounded-2xl bg-rose-950/95 border-2 border-rose-500 text-rose-100 px-5 py-3.5 shadow-xl flex items-center justify-between gap-4">
          <div className="flex items-start gap-3 min-w-0">
            <span className="mt-1.5 w-2.5 h-2.5 rounded-full bg-rose-400 animate-pulse shrink-0" />
            <div className="min-w-0">
              <div className="text-[11px] font-extrabold uppercase tracking-[0.12em] text-rose-300">
                HAND / GATE SAFETY STOP
              </div>
              <div className="text-sm sm:text-base font-bold text-white break-words mt-0.5">
                {alertMessage}
              </div>
            </div>
          </div>
          {ros?.hand?.hottest_joint && handMaxTemp != null && (
            <span className="shrink-0 text-xs font-mono px-2.5 py-1 rounded-lg bg-rose-900/90 border border-rose-400/50 text-rose-100">
              {ros.hand.hottest_joint}: {handMaxTemp.toFixed(1)}°C
            </span>
          )}
        </div>
      )}

      {/* Top Row: Hero Banner + Quick Rollout Gate Control */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div
          className={`lg:col-span-7 rounded-2xl bg-gradient-to-br ${heroCls} border-2 px-6 py-5 shadow-xl flex items-center justify-between gap-6 transition-colors`}
        >
          <div className="min-w-0">
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">
              Active Grasp State (EMA)
            </div>
            <div className="text-2xl sm:text-4xl font-extrabold tracking-tight text-white truncate mt-0.5">
              {cur ? cur.state_name || 'REGRESSION ONLY' : 'WAITING FOR STREAM...'}
            </div>
            <div className="text-xs sm:text-sm text-white/85 mt-2 tabular-mono">
              {cur
                ? `Raw: ${cur.raw_state_name || '-'}  •  EMA α=${cur.ema_alpha ?? 0.35}  •  Transitions: ${ros?.transitions ?? 0}`
                : 'Start deploy / deploy_relative in "Deploy & Checkpoints" or test with Mock:'}
            </div>
            {!cur && !appState?.processes?.policy?.running && (
              <button
                type="button"
                onClick={handleQuickMock}
                className="mt-2.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-sky-600 hover:bg-sky-500 text-white shadow cursor-pointer"
              >
                ▶ Start Mock Demo (Ep {deployForm.mockEpisode})
              </button>
            )}
          </div>
          <div className="text-right shrink-0">
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">Progress</div>
            <div className="text-3xl sm:text-4xl font-extrabold text-white tabular-mono whitespace-nowrap">
              {cur ? `${prog.toFixed(1)} %` : '-- %'}
            </div>
            <div className="text-[11px] text-white/70 tabular-mono mt-1">
              t = {(cur?.dt ?? 0).toFixed(1)}s
            </div>
          </div>
        </div>

        {/* Gate + Quick Rollout Controls */}
        <div className="lg:col-span-5 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-xl flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {cur?.stopped ? (
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-emerald-950 border border-emerald-500 text-emerald-200">
                  <span className="w-2 h-2 rounded-full bg-emerald-400" />
                  ACTIVE: STOPPED
                </span>
              ) : cur?.would_stop ? (
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-purple-950 border border-purple-500 text-purple-200">
                  <span className="w-2 h-2 rounded-full bg-purple-400" />
                  SHADOW: WOULD STOP
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-slate-800 border border-slate-600 text-slate-200">
                  <span className="w-2 h-2 rounded-full bg-slate-400" />
                  {cur?.stop_enabled ? 'ACTIVE STOP ARMED' : 'SHADOW MODE • NO STOP'}
                </span>
              )}
              <span className="text-xs text-slate-400 tabular-mono">
                {cons}/{pat}
              </span>
              <div className="flex items-center gap-1">
                {Array.from({ length: pat }).map((_, idx) => (
                  <span
                    key={idx}
                    className={`w-2.5 h-2.5 rounded-full ${
                      idx < cons
                        ? cur?.stopped
                          ? 'bg-emerald-400 shadow-[0_0_8px_#22c55e]'
                          : 'bg-purple-400 shadow-[0_0_8px_#a855f7]'
                        : 'bg-slate-700'
                    }`}
                  />
                ))}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              {ros?.hand?.age_s != null && (
                <span
                  title={
                    ros.hand.hottest_joint && handMaxTemp != null
                      ? `Hottest: ${ros.hand.hottest_joint} (${handMaxTemp.toFixed(1)}°C)`
                      : 'Tesollo DG-5F Hand Status'
                  }
                  className={`text-[11px] font-semibold px-2 py-0.5 rounded-md border tabular-mono ${
                    handErrCode > 0 || handDisconnected || handStale
                      ? 'bg-rose-950 border-rose-500 text-rose-200'
                      : handMaxTemp != null && handMaxTemp >= 58
                        ? 'bg-amber-950 border-amber-500 text-amber-200'
                        : 'bg-emerald-950/80 border-emerald-500/60 text-emerald-200'
                  }`}
                >
                  {handErrCode > 0
                    ? `Hand ERR ${handErrCode}`
                    : handDisconnected || handStale
                      ? 'Hand OFF'
                      : handMaxTemp != null && handMaxTemp >= 58
                        ? `Hand ${handMaxTemp.toFixed(0)}°C`
                        : handMaxTemp != null
                          ? `Hand OK · ${handMaxTemp.toFixed(0)}°C`
                          : 'Hand OK'}
                </span>
              )}
              <span
                className={`text-[11px] font-semibold px-2 py-0.5 rounded-md tabular-mono ${
                  gateErr
                    ? 'bg-rose-950 border border-rose-500 text-rose-200'
                    : 'bg-slate-800/90 text-slate-300'
                }`}
              >
                Gate: {gateState}
              </span>
            </div>
          </div>

          {/* Position + Height + Notes */}
          <div className="flex flex-wrap items-center gap-1.5">
            <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-lg border border-slate-800">
              {positions.map((p) => (
                <button
                  key={p.code}
                  type="button"
                  title={p.label}
                  onClick={() => setPos(p.code)}
                  className={`px-2 py-1 text-xs font-bold rounded-md transition cursor-pointer ${
                    pos === p.code ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                  }`}
                >
                  {p.code}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-lg border border-slate-800">
              {(['unten', 'mitte', 'oben'] as const).map((h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => setHeight(h)}
                  className={`px-2 py-1 text-xs font-semibold rounded-md transition cursor-pointer ${
                    height === h ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                  }`}
                >
                  {h}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-lg border border-slate-800">
              {(config?.vocabulary?.folienlagen ?? [{ code: 'L1' }, { code: 'L2' }, { code: 'L3' }]).map((l) => (
                <button
                  key={l.code}
                  type="button"
                  onClick={() => onUpdatePreset?.({ folienlage: l.code })}
                  className={`px-2 py-1 text-xs font-bold rounded-md transition cursor-pointer ${
                    preset?.folienlage === l.code ? 'bg-cyan-600 text-white' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                  }`}
                >
                  {l.code}
                </button>
              ))}
            </div>
            {(() => {
              const isRetry = (deployForm.loggerNotes || '').trim().toLowerCase() === 'retry'
              return (
                <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-lg border border-slate-800">
                  <button
                    type="button"
                    title="Normaler Rollout (setzt Notes leer)"
                    onClick={() => {
                      onUpdateForm({ loggerNotes: '' })
                      onUpdatePreset?.({ notes: '' })
                    }}
                    className={`px-2 py-1 text-xs font-bold rounded-md transition cursor-pointer ${
                      !isRetry ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    Normal
                  </button>
                  <button
                    type="button"
                    title="Retry-Rollout (setzt Notes = 'Retry')"
                    onClick={() => {
                      onUpdateForm({ loggerNotes: 'Retry' })
                      onUpdatePreset?.({ notes: 'Retry' })
                    }}
                    className={`px-2 py-1 text-xs font-bold rounded-md transition cursor-pointer ${
                      isRetry
                        ? 'bg-amber-600 text-white shadow-[0_0_10px_rgba(245,158,11,0.45)]'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    Retry
                  </button>
                </div>
              )
            })()}
            <select
              value={preset?.bauteil || ''}
              onChange={(e) => onUpdatePreset?.({ bauteil: e.target.value || null })}
              className="bg-[#0b1120] border border-slate-700/80 rounded-lg px-2 py-1.5 text-xs text-slate-200"
              title="Active part for rollout metadata"
            >
              {(config?.vocabulary?.bauteile ?? []).map((b) => (
                <option key={b.code} value={b.code}>
                  {b.label}
                </option>
              ))}
            </select>
            <input
              type="text"
              value={deployForm.loggerNotes}
              onChange={(e) => onUpdateForm({ loggerNotes: e.target.value })}
              placeholder="Notes / Condition"
              className="flex-1 min-w-[120px] bg-[#0b1120] border border-slate-700/80 rounded-lg px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
            />
          </div>

          <div className="flex items-center justify-between gap-2 pt-0.5">
            <div className="flex flex-wrap items-center gap-3">
              <label className="flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={autoLogger}
                  onChange={(e) => setAutoLogger(e.target.checked)}
                  className="rounded accent-sky-500"
                />
                <span>Auto-logger</span>
              </label>
              <label
                className="flex items-center gap-1.5 text-xs text-amber-200 cursor-pointer select-none"
                title="Startet den externen RealSense-Docker (RGB-only, beste Auflösung) und speichert pro Rollout eine customer_clip.mp4"
              >
                <input
                  type="checkbox"
                  checked={deployForm.loggerCustomerClip}
                  onChange={async (e) => {
                    const next = e.target.checked
                    onUpdateForm({ loggerCustomerClip: next })
                    try {
                      if (next) {
                        onToast('Starte RealSense Customer-Cam Docker...')
                        const res = await apiPost<{ ok: boolean; output?: string }>('/api/customer_cam/start', {})
                        onToast(res.output?.split('\n').pop() || 'RealSense Customer-Cam aktiv')
                      } else {
                        await apiPost('/api/customer_cam/stop', {})
                        onToast('RealSense Customer-Cam gestoppt')
                      }
                    } catch (err) {
                      onToast((err as Error).message, true)
                    }
                  }}
                  className="rounded accent-amber-500"
                />
                <span>Customer Clip</span>
              </label>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={gateBusy}
                onClick={() => handleGateStart(false)}
                className="px-3 py-1.5 rounded-lg text-xs font-bold bg-emerald-600 hover:bg-emerald-500 text-white transition cursor-pointer disabled:opacity-50"
              >
                Start {pos} ({height})
              </button>
              <button
                type="button"
                disabled={gateBusy}
                onClick={() => handleGateStart(true)}
                title="Sets /policy_gate = true directly (without moving to start pose)"
                className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-slate-700 hover:bg-slate-600 text-slate-200 transition cursor-pointer"
              >
                Gate True
              </button>
              <button
                type="button"
                onClick={async () => {
                  try {
                    await apiPost('/api/gate/release', { duration_s: 1.2 })
                    onToast('Pinch Release (1.2s): Daumen/Zeigefinger geöffnet — Policy läuft weiter')
                  } catch (e) {
                    onToast((e as Error).message, true)
                  }
                }}
                title="Öffnet nur Daumen/Zeigefinger für 1,2 s (Daumen bleibt in Pinch-Position, Policy läuft für Retry-Test weiter)"
                className="px-2.5 py-1.5 rounded-lg text-xs font-bold bg-amber-600 hover:bg-amber-500 text-white shadow-sm transition cursor-pointer"
              >
                Release
              </button>
              <button
                type="button"
                onClick={onStopGate}
                className="px-3 py-1.5 rounded-lg text-xs font-extrabold bg-red-600 hover:bg-red-500 text-white shadow-sm cursor-pointer"
              >
                STOP
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Main Bento Grid: Left Plots (7 cols) + Right Probs & Side-by-Side Dual Cameras (5 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-7 space-y-4">
          {/* Plot 1: Regression */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex items-center justify-between mb-2.5">
              <div className="flex items-baseline gap-2.5">
                <h3 className="text-sm font-bold text-slate-100">1. Regression Head</h3>
                <span className="text-xs text-slate-500">Continuous Progress [0..1]</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold tabular-mono bg-rose-950/70 border border-rose-800 text-rose-300">
                  Gate ≥ {th.toFixed(2)}
                </span>
                <button
                  type="button"
                  onClick={handleResetCharts}
                  className="text-[11px] text-slate-400 hover:text-slate-200 px-2 py-0.5 rounded border border-slate-700/70 cursor-pointer"
                >
                  Clear
                </button>
              </div>
            </div>
            <ProgressChart history={ros?.history ?? []} theme={theme} />
          </div>

          {/* Plot 2: Classifier */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex items-center justify-between mb-2.5">
              <div className="flex items-baseline gap-2.5">
                <h3 className="text-sm font-bold text-slate-100">2. Classifier Head</h3>
                <span className="text-xs text-slate-500">Grasp State [0..3]</span>
              </div>
              <div className="flex items-center gap-4 text-[11px] text-slate-400">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3.5 h-0.5 bg-emerald-400 rounded-full" />
                  EMA
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3.5 border-t-2 border-dashed border-slate-400" />
                  Raw
                </span>
              </div>
            </div>
            <ClassifierChart history={ros?.history ?? []} theme={theme} />
          </div>

          {/* Plot 3: EE-Pose */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="flex items-baseline gap-2.5">
                <h3 className="text-sm font-bold text-slate-100">3. End-Effector Pose</h3>
                <span className="text-xs text-slate-500">Δ Position [mm] · base_link → tool0</span>
              </div>
              <div className="flex flex-wrap items-center gap-2.5 text-[11px] tabular-mono">
                {ee && typeof ee.x === 'number' && typeof ee.y === 'number' && typeof ee.z === 'number' && typeof ee.dz === 'number' ? (
                  <>
                    <span className="inline-flex items-center gap-1 text-blue-400">
                      <span className="w-2 h-2 rounded-full bg-blue-400" />X {ee.x.toFixed(3)}m
                    </span>
                    <span className="inline-flex items-center gap-1 text-violet-400">
                      <span className="w-2 h-2 rounded-full bg-violet-400" />Y {ee.y.toFixed(3)}m
                    </span>
                    <span className="inline-flex items-center gap-1 text-emerald-400 font-bold">
                      <span className="w-2 h-2 rounded-full bg-emerald-400" />Z {ee.z.toFixed(3)}m ({ee.dz >= 0 ? '+' : ''}
                      {(ee.dz * 1000).toFixed(0)}mm)
                    </span>
                    {ee.tz != null && (
                      <span className="text-amber-300">⋯ TgtZ {ee.tz.toFixed(3)}m</span>
                    )}
                    <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300">{ee.source}</span>
                  </>
                ) : (
                  <span className="text-slate-500">No TF / mock EE signal</span>
                )}
              </div>
            </div>
            <EePoseChart history={ros?.ee_history ?? []} theme={theme} />
          </div>
        </div>

        {/* Right Column: Probabilities + Dual Cameras side-by-side + Action/Buffer card */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold text-slate-100">Class Probabilities (EMA)</h3>
              <span className="text-[11px] text-slate-400 tabular-mono">
                Buf: {ros?.buffer?.depth ?? '-'} • {ros?.history?.length ?? 0} smp
              </span>
            </div>
            <div className="space-y-3">
              {STATE_NAMES.map((name, idx) => {
                const p = Math.max(0, Math.min(1, probs[idx] ?? 0))
                const active = idx === sid
                return (
                  <div key={name}>
                    <div className="flex items-center justify-between text-xs mb-1">
                      <span className={`inline-flex items-center gap-2 font-bold ${active ? 'text-white' : 'text-slate-400'}`}>
                        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: ACCENT_HEX[idx] }} />
                        {idx} {name}
                      </span>
                      <span className="tabular-mono font-bold text-slate-200">{p.toFixed(2)}</span>
                    </div>
                    <div className="h-2.5 bg-[#0b1120] rounded-full border border-slate-800 overflow-hidden p-[1px]">
                      <div
                        className="h-full rounded-full transition-all duration-75"
                        style={{ width: `${(p * 100).toFixed(1)}%`, backgroundColor: ACCENT_HEX[idx] }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>

          {/* Dual Cameras side-by-side */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-100">Live Cameras</h3>
              <span className="text-[11px] text-slate-400">Wrist (Gemini) + Front (ZED 2i) + Customer (RealSense)</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-slate-300">Wrist Camera</span>
                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${wristB.cls}`}>
                    {wristB.label}
                  </span>
                </div>
                <div
                  className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[4/3] border-2 transition-colors"
                  style={{ borderColor: eeBorder }}
                >
                  <img
                    src={`/api/cam/wrist.jpg?t=${camTick}`}
                    alt="Wrist Camera"
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-slate-300">Front (ZED 2i)</span>
                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${frontB.cls}`}>
                    {frontB.label}
                  </span>
                </div>
                <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[4/3] border border-[#23324d]">
                  <img
                    src={`/api/cam/front.jpg?t=${camTick}`}
                    alt="Front Camera"
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>

              <div className="space-y-1.5 sm:col-span-2">
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-slate-300">Customer (RealSense)</span>
                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${custB.cls}`}>
                    {custB.label}
                  </span>
                </div>
                <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-video border border-[#23324d]">
                  <img
                    src={`/api/cam/customer.jpg?t=${camTick}`}
                    alt="Customer Camera"
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Active Run & Logger Summary */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg text-xs">
            <div className="bg-[#0b1120] rounded-xl border border-slate-800 px-3 py-2.5 min-w-0 flex items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">Active Run / Logger</div>
                <div className="text-xs font-bold text-sky-300 tabular-mono truncate mt-0.5">
                  {deployForm.mode === 'mock'
                    ? `Mock Ep ${deployForm.mockEpisode}`
                    : `${deployForm.loggerLabel} • ${deployForm.ckptFile}`}
                </div>
              </div>
              {deployForm.loggerNotes && (
                <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 text-[10px] font-semibold shrink-0 max-w-[180px] truncate">
                  {deployForm.loggerNotes}
                </span>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Collapsible Live Terminal Log Drawer */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] overflow-hidden shadow-lg">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-800/80">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setShowLogs(!showLogs)}
              className="text-xs font-bold text-slate-200 hover:text-white cursor-pointer"
            >
              {showLogs ? '▼' : '▶'} Live Process Console ({logTab === 'policy' ? policyLogs.length : loggerLogs.length} lines)
            </button>
            <div className="flex items-center gap-1 bg-[#0b1120] p-0.5 rounded-lg border border-slate-800">
              <button
                type="button"
                onClick={() => {
                  setLogTab('policy')
                  setShowLogs(true)
                }}
                className={`px-2.5 py-0.5 rounded-md text-xs font-semibold cursor-pointer ${
                  logTab === 'policy' ? 'bg-slate-700 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                Policy
              </button>
              <button
                type="button"
                onClick={() => {
                  setLogTab('logger')
                  setShowLogs(true)
                }}
                className={`px-2.5 py-0.5 rounded-md text-xs font-semibold cursor-pointer ${
                  logTab === 'logger' ? 'bg-slate-700 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                Logger
              </button>
            </div>
          </div>
          <span className="text-[11px] text-slate-500 tabular-mono">
            Policy: {appState?.processes?.policy?.running ? 'RUNNING' : 'IDLE'} • Logger:{' '}
            {appState?.processes?.logger?.running ? 'RECORDING/ARMED' : 'IDLE'}
          </span>
        </div>
        {showLogs && (
          <pre className="p-3 bg-[#090e1a] text-[11px] leading-relaxed text-slate-300 tabular-mono max-h-56 overflow-y-auto whitespace-pre-wrap">
            {(logTab === 'policy' ? policyLogs : loggerLogs).slice(-120).map((l) => l.line).join('\n') ||
              'No output in this slot yet.'}
          </pre>
        )}
      </div>
    </div>
  )
}
