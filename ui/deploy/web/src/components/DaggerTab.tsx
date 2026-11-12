import React, { useState } from 'react'
import { apiPost } from '../api'
import { AppStateResponse, ConfigResponse, RecordingPreset } from '../types'
import { ConditionBar } from './ConditionBar'

const DAGGER_HERO: Record<string, string> = {
  OFFLINE: 'from-slate-800 to-slate-900 border-slate-700',
  IDLE: 'from-slate-700 to-slate-900 border-slate-500/70',
  APPROACHING: 'from-cyan-700 to-slate-900 border-cyan-400/70',
  POLICY: 'from-emerald-600 to-emerald-950 border-emerald-400/70',
  PAUSED: 'from-amber-600 to-amber-950 border-amber-400/70',
  TELEOP: 'from-purple-600 to-purple-950 border-purple-400/70',
}

interface Props {
  config: ConfigResponse | null
  appState: AppStateResponse | null
  camTick: number
  logs: Array<{ id: number; t: number; line: string }>
  onUpdatePreset: (patch: Partial<RecordingPreset>) => Promise<void>
  onRefreshConfig: () => Promise<void>
  onOpenEpisodesLabeling: () => void
  onToast: (msg: string, isErr?: boolean) => void
}

export const DaggerTab: React.FC<Props> = ({
  config,
  appState,
  camTick,
  logs,
  onUpdatePreset,
  onRefreshConfig,
  onOpenEpisodesLabeling,
  onToast,
}) => {
  const [busy, setBusy] = useState(false)
  const [showLogs, setShowLogs] = useState(false)

  const rec = appState?.recorder
  const daggerProcRunning = Boolean(appState?.processes?.dagger?.running)
  const isDaggerRecorder = Boolean(
    rec?.online && (rec.mode === 'hg_dagger' || rec.mode === 'mock_hg_dagger'),
  )
  const state = isDaggerRecorder ? rec!.state : daggerProcRunning ? 'IDLE' : 'OFFLINE'
  const heroCls = DAGGER_HERO[state] || DAGGER_HERO.OFFLINE

  const preset = appState?.preset ?? config?.preset
  const pos = (preset?.position || 'P1').toUpperCase()
  const height = (preset?.boxhoehe || 'mitte').toLowerCase()
  const activeCtrl = rec?.active_controller || 'cartesian_motion_controller'
  const frames = rec?.frames_by_mode || {}
  const checks = rec?.checks || {}

  const startNode = async (mode: 'mock' | 'hardware') => {
    setBusy(true)
    try {
      await apiPost('/api/dagger/start', {
        mode,
        collection: preset?.collection || 'test_collection',
      })
      onToast(mode === 'mock' ? 'Mock HG-DAgger simulator started' : 'Hardware record_dagger.py started in ros2_dev')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const stopNode = async () => {
    setBusy(true)
    try {
      await apiPost('/api/dagger/stop', {})
      onToast('HG-DAgger node stopped')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const sendCmd = async (cmd: string) => {
    setBusy(true)
    try {
      await apiPost('/api/dagger/cmd', { cmd, position: pos, height })
      onToast(`HG-DAgger: ${cmd}`)
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const triggerVive = async () => {
    try {
      await apiPost('/api/record/vive', {})
      onToast('Vive Button 3 triggered')
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const readinessItems = [
    ['Arm Joints', checks.arm_ready],
    ['Wrist Cam', checks.wrist_live],
    ['Fingertip F/T', checks.ft_live],
    ['Hand Joints', checks.hand_joints_live],
    ['Hand Action', checks.hand_action_live],
    ['Teleop Arm', checks.arm_action_live],
    ['Policy Arm', checks.policy_arm_action_live],
  ] as const

  const isMockRec = Boolean(appState?.mock_mode || rec?.mode === 'mock_hg_dagger')
  const nodeReady = daggerProcRunning || Boolean(appState?.mock_mode)
  const canSetup = state === 'IDLE' && nodeReady && !busy
  const isApproaching = state === 'APPROACHING'
  const canAbortApproach = isApproaching && !busy
  const inEpisode = state === 'POLICY' || state === 'PAUSED' || state === 'TELEOP'

  const canPausePolicy = state === 'POLICY' && !busy
  const canResume = state === 'PAUSED' && !busy
  const canVive = inEpisode && isMockRec && !busy
  const canFinish = inEpisode && !busy
  const canDiscard = (inEpisode || isApproaching) && !busy

  const stepBtn = (enabled: boolean, activePalette: string) =>
    enabled
      ? `${activePalette} text-white shadow-md ring-1 ring-white/15 hover:brightness-110 active:scale-[0.99] cursor-pointer transition`
      : 'bg-slate-900/50 text-slate-500 border border-slate-800 cursor-not-allowed shadow-none transition'

  const viveNextLabel =
    state === 'POLICY'
      ? 'POLICY → PAUSED'
      : state === 'PAUSED'
      ? 'PAUSED → TELEOP'
      : state === 'TELEOP'
      ? 'TELEOP → PAUSED'
      : 'Start Episode First'

  return (
    <div className="space-y-3">
      {/* Row 1: Top Hero + Process Control */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
        <div
          className={`lg:col-span-7 rounded-2xl bg-gradient-to-br ${heroCls} border-2 px-5 py-3.5 shadow-xl flex flex-wrap items-center justify-between gap-3`}
        >
          <div className="min-w-0 space-y-0.5">
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">
              HG-DAgger State ({isDaggerRecorder ? rec?.mode : 'stopped'})
            </div>
            <div className="text-3xl font-extrabold tracking-tight text-white">
              {state}
            </div>
            <div className="text-xs text-white/85 tabular-mono flex flex-wrap gap-x-3 gap-y-0.5 pt-0.5">
              <span>Controller: <b>{activeCtrl}</b></span>
              <span>Interventions: <b>{rec?.interventions ?? 0}</b></span>
              <span>Episode: <b>{rec?.active_episode || `next #${String(rec?.episode_idx ?? 0).padStart(3, '0')}`}</b></span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center shrink-0">
            <div className="bg-black/25 rounded-xl px-3 py-1.5 border border-white/10">
              <div className="text-[10px] uppercase text-emerald-200 font-bold">Policy</div>
              <div className="text-base font-extrabold text-white tabular-mono">{frames.policy ?? 0}</div>
            </div>
            <div className="bg-black/25 rounded-xl px-3 py-1.5 border border-white/10">
              <div className="text-[10px] uppercase text-amber-200 font-bold">Paused</div>
              <div className="text-base font-extrabold text-white tabular-mono">{frames.paused ?? 0}</div>
            </div>
            <div className="bg-black/25 rounded-xl px-3 py-1.5 border border-white/10">
              <div className="text-[10px] uppercase text-purple-200 font-bold">Teleop</div>
              <div className="text-base font-extrabold text-white tabular-mono">{frames.teleop ?? 0}</div>
            </div>
          </div>
        </div>

        {/* Process Launcher & Readiness */}
        <div className="lg:col-span-5 bg-[#131c31] rounded-2xl border border-[#23324d] p-3.5 shadow-xl flex flex-col justify-between gap-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-xs font-bold text-slate-100">HG-DAgger Recorder Process</div>
              <div className="text-[11px] text-slate-400">
                SVO2 + Wrist Bag + Live ZED (/zed/zed_node/…)
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={busy}
                onClick={() => startNode('mock')}
                className="px-2.5 py-1.5 rounded-lg text-xs font-bold bg-amber-600 hover:bg-amber-500 text-white cursor-pointer"
              >
                ▶ Start Mock
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => startNode('hardware')}
                className="px-2.5 py-1.5 rounded-lg text-xs font-bold bg-sky-600 hover:bg-sky-500 text-white cursor-pointer"
              >
                ▶ Start Hardware
              </button>
              {daggerProcRunning && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={stopNode}
                  className="px-2.5 py-1.5 rounded-lg text-xs font-bold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
                >
                  Stop
                </button>
              )}
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {readinessItems.map(([lbl, ok]) => (
              <span
                key={lbl}
                className={`px-2 py-0.5 rounded-md text-[10px] font-bold border ${
                  ok
                    ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                {ok ? '● ' : '○ '}
                {lbl}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Row 2: Scene Condition (Left) + Live Cameras & Last Saved (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch">
        <div className="lg:col-span-6 bg-[#131c31] rounded-2xl border border-[#23324d] p-3.5 shadow-lg space-y-2.5 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-100">1. Scene Condition &amp; Collection</h3>
              <div className="text-[11px] text-slate-400">
                Set collection, height, slot &amp; foil layer before starting
              </div>
            </div>
            <button
              type="button"
              onClick={onOpenEpisodesLabeling}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-sky-300 border border-slate-700 cursor-pointer shrink-0"
            >
              Inspect in Labeling →
            </button>
          </div>
          <ConditionBar
            vocab={config?.vocabulary}
            preset={preset}
            onChange={onUpdatePreset}
            onRefreshConfig={onRefreshConfig}
            onToast={onToast}
            showCollection
            collections={config?.collections ?? []}
            compact
          />
        </div>

        <div className="lg:col-span-6 flex flex-col justify-between gap-2.5">
          <div className="grid grid-cols-2 gap-3 flex-1">
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-2.5 shadow-lg flex flex-col">
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-bold text-slate-200">Front ZED Camera</span>
                <span className="text-[10px] font-bold text-slate-400">
                  {appState?.ros?.cameras?.front?.source || 'LIVE/MOCK'}
                </span>
              </div>
              <div className="aspect-video bg-[#0b1120] rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center flex-1">
                <img
                  src={`/api/cam/front.jpg?t=${camTick}`}
                  alt="Front ZED Camera"
                  className="w-full h-full object-contain"
                />
              </div>
            </div>

            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-2.5 shadow-lg flex flex-col">
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-bold text-slate-200">Wrist Camera</span>
                <span className="text-[10px] font-bold text-slate-400">
                  {appState?.ros?.cameras?.wrist?.source || 'LIVE/MOCK'}
                </span>
              </div>
              <div className="aspect-video bg-[#0b1120] rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center flex-1">
                <img
                  src={`/api/cam/wrist.jpg?t=${camTick}`}
                  alt="Wrist Camera"
                  className="w-full h-full object-contain"
                />
              </div>
            </div>
          </div>

          {appState?.last_episode && (
            <div className="bg-[#131c31] rounded-xl border border-[#23324d] px-3.5 py-2 shadow-lg flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5 min-w-0">
                <span className="text-[10px] uppercase tracking-wider text-slate-400 font-bold shrink-0">
                  Last Saved
                </span>
                <span className="text-xs font-bold text-slate-100 tabular-mono truncate">
                  {appState.last_episode.collection} / {appState.last_episode.episode}
                </span>
              </div>
              <span
                className={`px-2.5 py-0.5 rounded-full text-[11px] font-extrabold uppercase shrink-0 ${
                  appState.last_episode.status === 'success'
                    ? 'bg-emerald-950 text-emerald-300 border border-emerald-600'
                    : 'bg-rose-950 text-rose-300 border border-rose-600'
                }`}
              >
                {appState.last_episode.status}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Row 3: Full-Width Horizontal Workflow Tree (Setup -> Intervention Loop -> Finish) */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-3.5 shadow-lg space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h3 className="text-sm font-bold text-slate-100">2. HG-DAgger Workflow Tree</h3>
            <span className="px-2 py-0.5 rounded-full text-[10px] font-extrabold uppercase tracking-wider bg-slate-800 border border-slate-700 text-slate-300 tabular-mono">
              {state}
            </span>
          </div>
          <span className="text-[11px] tabular-mono text-slate-400">
            Start Pose: <b>{pos}</b> · <b>{height}</b>
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-stretch">
          {/* Column 1: Setup & Launch */}
          <div className="lg:col-span-4 rounded-xl border border-slate-800 bg-[#0b1120] p-3 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-slate-400">
              <span>Setup (IDLE → POLICY)</span>
              <span
                className={
                  canSetup
                    ? 'text-emerald-400'
                    : isApproaching
                    ? 'text-cyan-300'
                    : 'text-slate-500'
                }
              >
                {canSetup
                  ? '● Ready'
                  : isApproaching
                  ? '● Moving…'
                  : inEpisode
                  ? 'Locked'
                  : 'Offline'}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={!canSetup}
                onClick={() => sendCmd('goto')}
                className={`flex-1 py-2 px-2.5 rounded-lg text-xs font-bold ${stepBtn(
                  canSetup,
                  'bg-cyan-700 border border-cyan-500',
                )}`}
              >
                1. Approach Start
              </button>
              <span className="text-slate-500 text-xs font-bold select-none">→</span>
              <button
                type="button"
                disabled={!canSetup}
                onClick={() => sendCmd('start')}
                className={`flex-1 py-2 px-2.5 rounded-lg text-xs font-bold ${stepBtn(
                  canSetup,
                  'bg-emerald-600 border border-emerald-400',
                )}`}
              >
                2. Start Policy
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={!canSetup}
                onClick={() => sendCmd('approach_and_start')}
                className={`flex-1 py-2 px-2.5 rounded-lg text-xs font-bold ${stepBtn(
                  canSetup,
                  'bg-sky-600 border border-sky-400',
                )}`}
              >
                ▶ Approach &amp; Start ({pos} · {height})
              </button>
              {isApproaching && (
                <button
                  type="button"
                  disabled={!canAbortApproach}
                  onClick={() => sendCmd('stop')}
                  className={`py-2 px-2.5 rounded-lg text-xs font-bold shrink-0 ${stepBtn(
                    canAbortApproach,
                    'bg-rose-600 border border-rose-400',
                  )}`}
                >
                  ✕ Cancel
                </button>
              )}
            </div>
          </div>

          {/* Column 2: Interactive Recovery Loop */}
          <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-[#0b1120] p-3 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-slate-400">
              <span>Intervention Loop (POLICY ⇄ PAUSED ⇄ TELEOP)</span>
              <span className={inEpisode ? 'text-sky-400' : 'text-slate-500'}>
                {inEpisode ? '● Active' : 'Locked'}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              <div
                className={`rounded-lg border px-2 py-1.5 text-center transition ${
                  state === 'POLICY'
                    ? 'bg-emerald-950/80 border-emerald-400 shadow-[0_0_10px_rgba(16,185,129,0.28)]'
                    : 'bg-slate-900/60 border-slate-800 opacity-60'
                }`}
              >
                <div className="text-[11px] font-extrabold text-emerald-300">
                  {state === 'POLICY' ? '● ' : ''}POLICY
                </div>
                <div className="text-[9px] text-slate-400 truncate">Autonomous</div>
              </div>

              <div
                className={`rounded-lg border px-2 py-1.5 text-center transition ${
                  state === 'PAUSED'
                    ? 'bg-amber-950/80 border-amber-400 shadow-[0_0_10px_rgba(245,158,11,0.28)]'
                    : 'bg-slate-900/60 border-slate-800 opacity-60'
                }`}
              >
                <div className="text-[11px] font-extrabold text-amber-300">
                  {state === 'PAUSED' ? '● ' : ''}PAUSED
                </div>
                <div className="text-[9px] text-slate-400 truncate">Hold (Filtered)</div>
              </div>

              <div
                className={`rounded-lg border px-2 py-1.5 text-center transition ${
                  state === 'TELEOP'
                    ? 'bg-purple-950/60 border-purple-400 shadow-[0_0_10px_rgba(168,85,247,0.28)]'
                    : 'bg-slate-900/60 border-slate-800 opacity-60'
                }`}
              >
                <div className="text-[11px] font-extrabold text-purple-300">
                  {state === 'TELEOP' ? '● ' : ''}TELEOP
                </div>
                <div className="text-[9px] text-slate-400 truncate">Intervention</div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 items-stretch">
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!canPausePolicy}
                  onClick={() => sendCmd('pause')}
                  title="Pause Policy and hold position (POLICY → PAUSED)"
                  className={`py-1.5 px-2 rounded-lg text-[11px] font-bold ${stepBtn(
                    canPausePolicy,
                    'bg-amber-600 border border-amber-400',
                  )}`}
                >
                  ⏸ Pause
                </button>
                <button
                  type="button"
                  disabled={!canResume}
                  onClick={() => sendCmd('resume')}
                  title="Resume autonomous Policy (PAUSED → POLICY)"
                  className={`py-1.5 px-2 rounded-lg text-[11px] font-bold ${stepBtn(
                    canResume,
                    'bg-emerald-600 border border-emerald-400',
                  )}`}
                >
                  ▶ Resume
                </button>
              </div>

              {isMockRec ? (
                <button
                  type="button"
                  disabled={!canVive}
                  onClick={triggerVive}
                  title="Simulator-only trigger for Vive Tracker Button 3 (POLICY → PAUSED and PAUSED ⇄ TELEOP)"
                  className={`py-1.5 px-2.5 rounded-lg text-[11px] font-bold flex items-center justify-between gap-1 ${stepBtn(
                    canVive,
                    'bg-purple-600 border border-purple-400',
                  )}`}
                >
                  <span className="truncate">⚡ Mock Vive</span>
                  <span className="text-[10px] opacity-90 tabular-mono shrink-0">{viveNextLabel}</span>
                </button>
              ) : (
                <div className="rounded-lg border border-slate-800/90 bg-slate-900/40 px-2 py-1 flex items-center justify-center text-center text-[10px] font-semibold text-purple-300">
                  {state === 'TELEOP'
                    ? 'Vive Btn 3 → Pause Teleop'
                    : state === 'PAUSED'
                    ? 'Vive Btn 3 → Enter Teleop'
                    : 'PAUSED ⇄ TELEOP via Vive Btn 3'}
                </div>
              )}
            </div>
          </div>

          {/* Column 3: Finish & Save */}
          <div className="lg:col-span-3 rounded-xl border border-slate-800 bg-[#0b1120] p-3 flex flex-col justify-between gap-2">
            <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-slate-400">
              <span>Finish &amp; Save</span>
              <span className={inEpisode ? 'text-emerald-400' : 'text-slate-500'}>
                {inEpisode ? '● Ready' : 'Locked'}
              </span>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-1 gap-1.5">
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!canFinish}
                  onClick={() => sendCmd('finish_success')}
                  className={`py-2 px-2 rounded-lg text-xs font-bold ${stepBtn(
                    canFinish,
                    'bg-emerald-700 border border-emerald-400',
                  )}`}
                >
                  ✓ Success
                </button>
                <button
                  type="button"
                  disabled={!canFinish}
                  onClick={() => sendCmd('finish_failed')}
                  className={`py-2 px-2 rounded-lg text-xs font-bold ${stepBtn(
                    canFinish,
                    'bg-rose-700 border border-rose-400',
                  )}`}
                >
                  ✕ Failed
                </button>
              </div>
              <button
                type="button"
                disabled={!canDiscard}
                onClick={() => sendCmd('discard')}
                className={`py-2 px-2.5 rounded-lg text-xs font-bold ${stepBtn(
                  canDiscard,
                  'bg-slate-600 border border-slate-400',
                )}`}
              >
                Discard Episode
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Row 4: Compact Collapsible Logs */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] px-3.5 py-2.5 shadow-lg">
        <button
          type="button"
          onClick={() => setShowLogs((v) => !v)}
          className="w-full flex items-center justify-between text-xs font-bold text-slate-200 cursor-pointer"
        >
          <span>HG-DAgger Node Logs ({logs.length})</span>
          <span className="text-slate-400">{showLogs ? '▲ Hide' : '▼ Show'}</span>
        </button>
        {showLogs && (
          <div className="mt-2 h-40 overflow-y-auto bg-[#0b1120] rounded-xl border border-slate-800 p-2.5 text-[11px] tabular-mono space-y-0.5">
            {logs.slice(-120).map((l) => (
              <div key={l.id} className="text-slate-300 break-all">
                {l.line}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
