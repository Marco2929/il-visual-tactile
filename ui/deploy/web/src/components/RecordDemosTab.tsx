import React, { useState } from 'react'
import { apiPost } from '../api'
import { AppStateResponse, ConfigResponse, RecordingPreset } from '../types'
import { ConditionBar } from './ConditionBar'

const STATE_HERO: Record<string, string> = {
  OFFLINE: 'from-slate-800 to-slate-900 border-slate-700',
  IDLE: 'from-slate-700 to-slate-900 border-slate-500/70',
  SETUP: 'from-blue-600 to-blue-950 border-blue-400/70',
  RECORDING: 'from-red-600 to-red-950 border-red-400/70',
  CONFIRMING: 'from-amber-600 to-amber-950 border-amber-400/70',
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

export const RecordDemosTab: React.FC<Props> = ({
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
  const procRunning = Boolean(appState?.processes?.recorder?.running)
  const isNormalRec = Boolean(rec?.online && (rec.mode === 'hardware' || rec.mode === 'mock'))
  const state = isNormalRec ? rec!.state : procRunning ? 'IDLE' : 'OFFLINE'
  const heroCls = STATE_HERO[state] || STATE_HERO.OFFLINE
  const preset = appState?.preset ?? config?.preset
  const checks = rec?.checks || {}

  const startRec = async (mode: 'mock' | 'hardware', auto = false) => {
    setBusy(true)
    try {
      await apiPost('/api/record/start', {
        mode,
        collection: preset?.collection || 'test_collection',
        auto,
      })
      onToast(mode === 'mock' ? 'Mock Teleop Recorder started' : 'Hardware record.py started in ros2_dev')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const stopRec = async () => {
    setBusy(true)
    try {
      await apiPost('/api/record/stop', {})
      onToast('Recorder stopped')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const pressVive = async () => {
    try {
      await apiPost('/api/record/vive', {})
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className={`lg:col-span-7 rounded-2xl bg-gradient-to-br ${heroCls} border-2 px-6 py-5 shadow-xl flex items-center justify-between gap-4`}>
          <div>
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">
              Teleop Demo Recorder (Random Start Poses)
            </div>
            <div className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mt-0.5">
              {state}
            </div>
            <div className="text-xs text-white/85 mt-2 tabular-mono">
              Collection: <b>{rec?.collection || preset?.collection || '-'}</b> · Episode #{String(rec?.episode_idx ?? 0).padStart(3, '0')}
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => startRec('mock', false)}
              className="px-3 py-2 rounded-xl text-xs font-bold bg-amber-600 hover:bg-amber-500 text-white cursor-pointer"
            >
              ▶ Start Mock
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => startRec('hardware', false)}
              className="px-3 py-2 rounded-xl text-xs font-bold bg-sky-600 hover:bg-sky-500 text-white cursor-pointer"
            >
              ▶ Start Hardware
            </button>
            {procRunning && (
              <button
                type="button"
                disabled={busy}
                onClick={stopRec}
                className="px-3 py-2 rounded-xl text-xs font-bold bg-black/30 hover:bg-black/50 text-white border border-white/25 cursor-pointer"
              >
                Stop
              </button>
            )}
          </div>
        </div>

        <div className="lg:col-span-5 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-xl flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-xs font-bold text-slate-100">Vive Tracker Workflow</div>
              <div className="text-[11px] text-slate-400">
                1. SETUP (random pose) → 2. RECORDING → 3. CONFIRMING (2s)
              </div>
            </div>
            <button
              type="button"
              onClick={pressVive}
              disabled={!isNormalRec || rec?.mode !== 'mock'}
              className="px-3 py-2 rounded-xl text-xs font-bold bg-purple-600 hover:bg-purple-500 disabled:bg-slate-800/50 disabled:text-slate-500 disabled:border disabled:border-slate-700 disabled:cursor-not-allowed text-white cursor-pointer transition"
            >
              Simulate Vive Click
            </button>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              ['Arm', checks.arm_ready],
              ['Wrist', checks.wrist_live],
              ['F/T', checks.ft_live],
              ['Hand', checks.hand_joints_live],
              ['Hand Cmd', checks.hand_action_live],
              ['Arm Cmd', checks.arm_action_live],
            ].map(([lbl, ok]) => (
              <span
                key={String(lbl)}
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

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-6 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-100">Active Recording Labels Preset</h3>
            <button
              type="button"
              onClick={onOpenEpisodesLabeling}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold text-sky-300 border border-slate-700 cursor-pointer"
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
          />
        </div>

        <div className="lg:col-span-6 space-y-4">
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-bold text-slate-200">Live Front Camera</span>
              <span className="text-[10px] text-slate-400 tabular-mono">
                {rec?.mode === 'mock' ? 'MOCK STREAM' : appState?.ros?.cameras?.front?.source || 'OFFLINE'}
              </span>
            </div>
            <div className="aspect-video bg-[#0b1120] rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center">
              <img
                src={`/api/record/live.jpg?t=${camTick}`}
                alt="Live Front Camera"
                className="w-full h-full object-contain"
              />
            </div>
          </div>

          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-3 shadow-lg">
            <button
              type="button"
              onClick={() => setShowLogs((v) => !v)}
              className="w-full flex items-center justify-between text-xs font-bold text-slate-200 cursor-pointer"
            >
              <span>Recorder Logs ({logs.length})</span>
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
      </div>
    </div>
  )
}
