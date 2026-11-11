import React, { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, apiPost } from './api'
import { DeployTab } from './components/DeployTab'
import { LabelingTab } from './components/LabelingTab'
import { LiveMonitorTab } from './components/LiveMonitorTab'
import { AppStateResponse, ConfigResponse, DeployFormState } from './types'

type TabId = 'live' | 'deploy' | 'label'

export default function App() {
  const [tab, setTab] = useState<TabId>('live')
  const [config, setConfig] = useState<ConfigResponse | null>(null)
  const [appState, setAppState] = useState<AppStateResponse | null>(null)
  const [camTick, setCamTick] = useState<number>(Date.now())
  const [toast, setToast] = useState<{ msg: string; isErr: boolean } | null>(null)

  const [policyLogs, setPolicyLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [loggerLogs, setLoggerLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const polSeqRef = useRef(0)
  const logSeqRef = useRef(0)
  const toastTimerRef = useRef<number | null>(null)

  const [deployForm, setDeployForm] = useState<DeployFormState>({
    mode: 'deploy_relative',
    runDir: '/ros2_ws/data/training/models/baselines/foil_lifting_relative-maniflow_multimodal_policy-0112_seed0',
    ckptFile: 'epoch=0040-val_action_mse=0.022836',
    inferenceSteps: 10,
    useProgress: true,
    progressCheckpoint: '/ros2_ws/data/training/models/progress_heads/prg_0008_mt_sqrt_inv/best_progress_head.pt',
    progressThreshold: 0.75,
    emaAlpha: 0.35,
    enableStop: false,
    mockEpisode: 275,
    mockStore: 'demos',
    mockHz: 20,
    mockLoop: false,
    loggerLabel: 'foil_lifting_relative_e40',
    loggerNotes: 'Palette Nominalhoehe',
    loggerBagWrist: true,
    loggerLogPc: true,
  })

  const showToast = useCallback((msg: string, isErr = false) => {
    setToast({ msg, isErr })
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4200)
  }, [])

  const updateForm = useCallback((patch: Partial<DeployFormState>) => {
    setDeployForm((prev) => ({ ...prev, ...patch }))
  }, [])

  const loadConfig = useCallback(async () => {
    try {
      const c = await apiGet<ConfigResponse>('/api/config')
      setConfig(c)
      const first = c.catalog?.curated?.[0]
      if (first) {
        const ph = c.catalog.progress_heads.find((p) => p.name === first.progress_head)?.path
        setDeployForm((prev) => ({
          ...prev,
          mode: first.mode,
          runDir: first.run_dir,
          ckptFile: first.ckpt_file,
          inferenceSteps: first.inference_steps,
          useProgress: first.use_progress,
          progressCheckpoint: ph || prev.progressCheckpoint,
          loggerLabel: first.default_label,
        }))
      }
    } catch (e) {
      showToast((e as Error).message, true)
    }
  }, [showToast])

  useEffect(() => {
    loadConfig()
  }, [loadConfig])

  // Poll live telemetry & process state
  useEffect(() => {
    let cancelled = false
    const interval = tab === 'live' ? 120 : 600
    const tick = async () => {
      try {
        const st = await apiGet<AppStateResponse>('/api/state')
        if (!cancelled) setAppState(st)
      } catch {}
    }
    tick()
    const id = window.setInterval(tick, interval)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [tab])

  // Poll camera image refresh timestamp on live tab
  useEffect(() => {
    if (tab !== 'live') return
    const id = window.setInterval(() => setCamTick(Date.now()), 110)
    return () => window.clearInterval(id)
  }, [tab])

  // Poll incremental logs
  useEffect(() => {
    let cancelled = false
    const pollLogs = async () => {
      try {
        const [pRes, lRes] = await Promise.all([
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(
            `/api/logs/policy?since=${polSeqRef.current}`,
          ),
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(
            `/api/logs/logger?since=${logSeqRef.current}`,
          ),
        ])
        if (cancelled) return
        if (pRes.seq < polSeqRef.current) {
          setPolicyLogs(pRes.lines)
          polSeqRef.current = pRes.seq
        } else if (pRes.lines.length > 0) {
          setPolicyLogs((prev) => [...prev.slice(-400), ...pRes.lines])
          polSeqRef.current = pRes.seq
        }
        if (lRes.seq < logSeqRef.current) {
          setLoggerLogs(lRes.lines)
          logSeqRef.current = lRes.seq
        } else if (lRes.lines.length > 0) {
          setLoggerLogs((prev) => [...prev.slice(-400), ...lRes.lines])
          logSeqRef.current = lRes.seq
        }
      } catch {}
    }
    pollLogs()
    const id = window.setInterval(pollLogs, 350)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [])

  const handleStopGate = useCallback(async () => {
    try {
      const res = await apiPost<{ ok: boolean; roundtrip_ms?: number }>('/api/gate/stop', {})
      showToast(`STOP GATE gesendet (/policy_gate=false) in ${res.roundtrip_ms ?? '?'} ms`)
    } catch (e) {
      showToast((e as Error).message, true)
    }
  }, [showToast])

  // Global ESC key sends fast Gate Stop (unless typing in input/textarea when not desired — wait ESC isn't typed!)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        handleStopGate()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [handleStopGate])

  const bridgeOk = Boolean(appState?.ros?.ok)
  const policyRunning = Boolean(appState?.processes?.policy?.running)
  const loggerRunning = Boolean(appState?.processes?.logger?.running)
  const gateStatus = appState?.ros?.gate?.status || 'idle'

  return (
    <div className="min-h-screen flex flex-col">
      {/* Persistent Top Bar */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-[#0b1120]/90 border-b border-[#23324d] px-4 sm:px-6 py-3">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-4 flex-wrap">
            <div className="flex items-center gap-2.5">
              <div className="w-2.5 h-2.5 rounded-full bg-sky-400 shadow-[0_0_10px_#38bdf8]" />
              <span className="text-sm font-extrabold tracking-tight text-white">ManiFlow Workbench</span>
              <span className="text-[11px] tabular-mono px-2 py-0.5 rounded-md bg-slate-800 text-slate-400 border border-slate-700">
                :8790
              </span>
            </div>

            {/* Tabs */}
            <nav className="flex items-center gap-1 bg-[#131c31] p-1 rounded-xl border border-[#23324d]">
              {(
                [
                  ['live', 'Live Monitor & Gate'],
                  ['deploy', 'Deploy & Checkpoints'],
                  ['label', 'Rollouts & Labeling'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setTab(id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-bold transition cursor-pointer ${
                    tab === id ? 'bg-sky-600 text-white shadow' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {label}
                </button>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            {/* Live Health Pills */}
            <div className="hidden md:flex items-center gap-1.5 text-[11px] font-semibold">
              <span
                className={`px-2.5 py-1 rounded-full border ${
                  bridgeOk
                    ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                    : 'bg-red-950/60 border-red-700/70 text-red-300'
                }`}
              >
                Bridge {bridgeOk ? 'ON' : 'OFF'}
              </span>
              <span
                className={`px-2.5 py-1 rounded-full border ${
                  policyRunning
                    ? 'bg-sky-950/60 border-sky-600/70 text-sky-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Policy: {policyRunning ? String(appState?.processes?.policy?.meta?.mode || 'RUN') : 'IDLE'}
              </span>
              <span
                className={`px-2.5 py-1 rounded-full border ${
                  loggerRunning
                    ? 'bg-indigo-950/60 border-indigo-600/70 text-indigo-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Logger: {loggerRunning ? 'ARMED' : 'IDLE'}
              </span>
              <span className="px-2.5 py-1 rounded-full border bg-slate-900 border-slate-700 text-slate-300 tabular-mono">
                Gate: {gateStatus}
              </span>
            </div>

            {/* Always-Visible Fast Gate Stop Button */}
            <button
              type="button"
              onClick={handleStopGate}
              title="Publiziert sofort /policy_gate = false & /rollout_gate_cmd = stop (Shortcut: ESC)"
              className="px-4 py-2 rounded-xl text-xs font-extrabold bg-red-600 hover:bg-red-500 active:scale-[0.98] text-white shadow-[0_0_20px_rgba(220,38,38,0.45)] border border-red-400/50 transition cursor-pointer"
            >
              STOP GATE (ESC)
              {appState?.last_stop_ms !== null && appState?.last_stop_ms !== undefined && (
                <span className="ml-1.5 text-[10px] opacity-85 tabular-mono">{appState.last_stop_ms}ms</span>
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto p-4 sm:p-5">
        {tab === 'live' && (
          <LiveMonitorTab
            appState={appState}
            config={config}
            deployForm={deployForm}
            onUpdateForm={updateForm}
            onStopGate={handleStopGate}
            camTick={camTick}
            policyLogs={policyLogs}
            loggerLogs={loggerLogs}
            onToast={showToast}
          />
        )}
        {tab === 'deploy' && (
          <DeployTab
            config={config}
            appState={appState}
            form={deployForm}
            onUpdateForm={updateForm}
            onRefreshConfig={loadConfig}
            policyLogs={policyLogs}
            loggerLogs={loggerLogs}
            onGoLive={() => setTab('live')}
            onToast={showToast}
          />
        )}
        {tab === 'label' && (
          <LabelingTab config={config} defaultGroup={deployForm.loggerLabel} onToast={showToast} />
        )}
      </main>

      {toast && (
        <div
          className={`fixed bottom-4 right-4 z-50 px-4 py-2.5 rounded-xl border text-xs font-bold shadow-2xl ${
            toast.isErr
              ? 'bg-red-950/95 border-red-500 text-red-100'
              : 'bg-slate-900/95 border-sky-500/70 text-slate-100'
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  )
}
