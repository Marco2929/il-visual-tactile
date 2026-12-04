import React, { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, apiPost } from './api'
import { BehaviorGraphsTab } from './components/BehaviorGraphsTab'
import { DaggerTab } from './components/DaggerTab'
import { DeployTab } from './components/DeployTab'
import { EvalTab } from './components/EvalTab'
import { LiveMonitorTab } from './components/LiveMonitorTab'
import { RecordDemosTab } from './components/RecordDemosTab'
import { UnifiedLabelingTab } from './components/UnifiedLabelingTab'
import { AppStateResponse, ConfigResponse, DeployFormState, EvalOverviewRun, RecordingPreset } from './types'

type TabId = 'live' | 'deploy' | 'eval' | 'record' | 'dagger' | 'label' | 'graphs'

export default function App() {
  const [tab, setTab] = useState<TabId>('live')
  const [evalFocusRunDir, setEvalFocusRunDir] = useState<string | null>(null)
  const [labelMode, setLabelMode] = useState<'rollouts' | 'episodes'>('rollouts')
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return localStorage.getItem('wb_theme') === 'light' ? 'light' : 'dark'
    } catch {
      return 'dark'
    }
  })
  const [config, setConfig] = useState<ConfigResponse | null>(null)
  const [appState, setAppState] = useState<AppStateResponse | null>(null)
  const [camTick, setCamTick] = useState<number>(Date.now())
  const [toast, setToast] = useState<{ msg: string; isErr: boolean } | null>(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('wb_theme', theme)
    } catch {}
  }, [theme])

  const [policyLogs, setPolicyLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [loggerLogs, setLoggerLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [recorderLogs, setRecorderLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [daggerLogs, setDaggerLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const polSeqRef = useRef(0)
  const logSeqRef = useRef(0)
  const recSeqRef = useRef(0)
  const dagSeqRef = useRef(0)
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
    loggerNotes: 'Pallet nominal height',
    loggerBagWrist: true,
    loggerLogPc: true,
    loggerCustomerClip: false,
  })

  const showToast = useCallback((msg: string, isErr = false) => {
    setToast({ msg, isErr })
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4200)
  }, [])

  const updateForm = useCallback((patch: Partial<DeployFormState>) => {
    setDeployForm((prev) => ({ ...prev, ...patch }))
  }, [])

  const initialConfigAppliedRef = useRef(false)

  const loadConfig = useCallback(
    async (silent = false) => {
      try {
        const c = await apiGet<ConfigResponse>('/api/config')
        setConfig(c)
        if (!initialConfigAppliedRef.current) {
          initialConfigAppliedRef.current = true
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
          if (c.mock_mode) {
            setTab('dagger')
          }
        }
      } catch (e) {
        if (!silent) showToast((e as Error).message, true)
      }
    },
    [showToast],
  )

  useEffect(() => {
    loadConfig()
  }, [loadConfig])

  // Continuously refresh model catalog in the background so newly pulled ClearML runs appear automatically
  useEffect(() => {
    const refreshIfVisible = () => {
      if (document.visibilityState === 'visible') {
        void loadConfig(true)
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
  }, [loadConfig])

  const refreshConfig = useCallback(() => loadConfig(false), [loadConfig])

  const updatePreset = useCallback(
    async (patch: Partial<RecordingPreset>) => {
      try {
        const res = await apiPost<{ ok: boolean; preset: RecordingPreset }>('/api/record/preset', patch)
        setAppState((prev) => (prev ? { ...prev, preset: res.preset } : prev))
        setConfig((prev) => (prev ? { ...prev, preset: res.preset } : prev))
      } catch (e) {
        showToast((e as Error).message, true)
      }
    },
    [showToast],
  )

  useEffect(() => {
    let cancelled = false
    const interval = tab === 'live' || tab === 'dagger' || tab === 'record' ? 140 : 600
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

  // After a reload the form would fall back to the first curated model. If a policy/logger
  // is already running server-side, adopt its parameters once so a Gate start does not
  // restart the logger under the wrong label/checkpoint.
  const adoptedRunningRef = useRef(false)
  useEffect(() => {
    if (adoptedRunningRef.current || !appState || !initialConfigAppliedRef.current) return
    adoptedRunningRef.current = true
    const pol = appState.processes?.policy
    const lg = appState.processes?.logger
    const pm = (pol?.running ? pol.meta : {}) as Record<string, any>
    const lm = (lg?.running ? lg.meta : {}) as Record<string, any>
    if (!pol?.running && !lg?.running) return
    const patch: Partial<DeployFormState> = {}
    if (pm.mode === 'deploy' || pm.mode === 'deploy_relative' || pm.mode === 'mock') patch.mode = pm.mode
    const runDir = pm.run_dir || lm.run_dir
    if (runDir) patch.runDir = runDir
    const ckpt = pm.ckpt_file || lm.ckpt
    if (ckpt) patch.ckptFile = ckpt
    if (lm.label) {
      patch.loggerLabel = lm.label
    } else if (runDir) {
      const base = String(runDir).split('/').pop() || ''
      const hit = config?.catalog?.curated?.find((c) => String(c.run_dir).split('/').pop() === base)
      if (hit) patch.loggerLabel = hit.default_label
    }
    if (typeof lm.inference_steps === 'number') patch.inferenceSteps = lm.inference_steps
    if (typeof lm.customer_clip === 'boolean') patch.loggerCustomerClip = lm.customer_clip
    if (typeof lm.bag_wrist === 'boolean') patch.loggerBagWrist = lm.bag_wrist
    if (typeof lm.log_pc === 'boolean') patch.loggerLogPc = lm.log_pc
    setDeployForm((prev) => ({ ...prev, ...patch }))
  }, [appState, config])

  // Logger notes always follow the Normal/Retry toggle stored in the server-side preset,
  // so the toggle shown in the UI is exactly what gets logged (also after a reload).
  const presetNotes = (appState?.preset ?? config?.preset)?.notes
  useEffect(() => {
    if (presetNotes === undefined || presetNotes === null) return
    const want = String(presetNotes).trim().toLowerCase() === 'retry' ? 'Retry' : ''
    setDeployForm((prev) => (prev.loggerNotes === want ? prev : { ...prev, loggerNotes: want }))
  }, [presetNotes])

  useEffect(() => {
    if (tab !== 'live' && tab !== 'dagger' && tab !== 'record') return
    const id = window.setInterval(() => setCamTick(Date.now()), 140)
    return () => window.clearInterval(id)
  }, [tab])

  useEffect(() => {
    let cancelled = false
    const pollLogs = async () => {
      try {
        const [pRes, lRes, rRes, dRes] = await Promise.all([
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(`/api/logs/policy?since=${polSeqRef.current}`),
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(`/api/logs/logger?since=${logSeqRef.current}`),
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(`/api/logs/recorder?since=${recSeqRef.current}`),
          apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(`/api/logs/dagger?since=${dagSeqRef.current}`),
        ])
        if (cancelled) return
        const apply = (
          res: { seq: number; lines: Array<{ id: number; t: number; line: string }> },
          ref: React.MutableRefObject<number>,
          setter: React.Dispatch<React.SetStateAction<Array<{ id: number; t: number; line: string }>>>,
        ) => {
          if (res.seq < ref.current) {
            setter(res.lines)
            ref.current = res.seq
          } else if (res.lines.length > 0) {
            setter((prev) => [...prev.slice(-300), ...res.lines])
            ref.current = res.seq
          }
        }
        apply(pRes, polSeqRef, setPolicyLogs)
        apply(lRes, logSeqRef, setLoggerLogs)
        apply(rRes, recSeqRef, setRecorderLogs)
        apply(dRes, dagSeqRef, setDaggerLogs)
      } catch {}
    }
    pollLogs()
    const id = window.setInterval(pollLogs, 400)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [])

  const handleStopGate = useCallback(async () => {
    try {
      const res = await apiPost<{ ok: boolean; roundtrip_ms?: number }>('/api/gate/stop', {})
      showToast(`STOP GATE sent (/policy_gate=false) in ${res.roundtrip_ms ?? '?'} ms`)
    } catch (e) {
      showToast((e as Error).message, true)
    }
  }, [showToast])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') handleStopGate()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [handleStopGate])

  const bridgeOk = Boolean(appState?.ros?.ok)
  const policyRunning = Boolean(appState?.processes?.policy?.running)
  const daggerRunning = Boolean(appState?.processes?.dagger?.running)
  const recRunning = Boolean(appState?.processes?.recorder?.running)
  const gateStatus = appState?.ros?.gate?.status || 'idle'

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-40 backdrop-blur-md bg-[#0b1120]/90 border-b border-[#23324d] px-4 sm:px-6 py-3">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3.5 flex-wrap">
            <div className="flex items-center gap-2">
              <div className="w-2.5 h-2.5 rounded-full bg-sky-400 shadow-[0_0_10px_#38bdf8]" />
              <span className="text-sm font-extrabold tracking-tight text-white">Operate</span>
              <span className="text-[11px] tabular-mono px-2 py-0.5 rounded-md bg-slate-800 text-slate-400 border border-slate-700">
                :8790
              </span>
              {appState?.mock_mode && (
                <span className="text-[10px] font-extrabold px-2 py-0.5 rounded-md bg-amber-950 text-amber-300 border border-amber-600">
                  MOCK
                </span>
              )}
            </div>

            <nav className="flex items-center gap-1 bg-[#131c31] p-1 rounded-xl border border-[#23324d] flex-wrap">
              {(
                [
                  ['live', 'Rollouts'],
                  ['deploy', 'Deploy'],
                  ['eval', 'Eval'],
                  ['record', 'Recording'],
                  ['dagger', 'DAgger'],
                  ['label', 'Labeling'],
                  ['graphs', 'Behavior Graphs'],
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

          <div className="flex items-center gap-2 flex-wrap">
            <div className="hidden xl:flex items-center gap-1.5 text-[11px] font-semibold">
              <span
                className={`px-2 py-1 rounded-full border ${
                  bridgeOk ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Bridge {bridgeOk ? 'ON' : 'OFF'}
              </span>
              <span
                className={`px-2 py-1 rounded-full border ${
                  policyRunning ? 'bg-sky-950/60 border-sky-600/70 text-sky-300' : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Policy: {policyRunning ? 'RUN' : 'IDLE'}
              </span>
              <span
                className={`px-2 py-1 rounded-full border ${
                  daggerRunning
                    ? 'bg-purple-950/60 border-purple-600/70 text-purple-300'
                    : recRunning
                    ? 'bg-blue-950/60 border-blue-600/70 text-blue-300'
                    : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Rec: {daggerRunning ? `DAGGER(${appState?.recorder?.state || 'IDLE'})` : recRunning ? appState?.recorder?.state || 'ON' : 'IDLE'}
              </span>
              <span className="px-2 py-1 rounded-full border bg-slate-900 border-slate-700 text-slate-300 tabular-mono">
                Gate: {gateStatus}
              </span>
            </div>

            <button
              type="button"
              id="theme-toggle-btn"
              onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
              title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="px-2.5 py-2 rounded-xl text-xs font-bold border border-slate-700 bg-slate-900 text-slate-200 hover:border-slate-500 transition cursor-pointer"
            >
              {theme === 'dark' ? '☀ Light' : '☾ Dark'}
            </button>

            <button
              type="button"
              onClick={handleStopGate}
              title="Publishes /policy_gate = false & /rollout_gate_cmd = stop immediately (Shortcut: ESC)"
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
            onUpdatePreset={updatePreset}
            onStopGate={handleStopGate}
            camTick={camTick}
            policyLogs={policyLogs}
            loggerLogs={loggerLogs}
            onToast={showToast}
            theme={theme}
          />
        )}
        {tab === 'deploy' && (
          <DeployTab
            config={config}
            appState={appState}
            form={deployForm}
            onUpdateForm={updateForm}
            onRefreshConfig={refreshConfig}
            policyLogs={policyLogs}
            loggerLogs={loggerLogs}
            onGoLive={() => setTab('live')}
            onOpenEval={(runDir) => {
              setEvalFocusRunDir(runDir)
              setTab('eval')
            }}
            onToast={showToast}
          />
        )}
        {tab === 'eval' && (
          <EvalTab
            theme={theme}
            initialRunDir={evalFocusRunDir}
            onUseInDeploy={(run: EvalOverviewRun) => {
              const bestStem =
                run.eval_summary?.best_ckpt_stem ||
                (run.eval_summary?.best_ckpt ? run.eval_summary.best_ckpt.replace(/\.ckpt$/, '') : null) ||
                run.checkpoints[0]?.stem ||
                ''
              updateForm({
                mode: run.suggested_mode,
                runDir: run.run_dir,
                ckptFile: bestStem,
                loggerLabel: `${run.task_name}_${bestStem.slice(0, 10)}`.replace(/[^a-zA-Z0-9_=.-]+/g, '_'),
              })
              setTab('deploy')
              showToast(`Loaded ${run.display_name || run.run_name} in Deploy tab`)
            }}
            onToast={showToast}
          />
        )}
        {tab === 'record' && (
          <RecordDemosTab
            config={config}
            appState={appState}
            camTick={camTick}
            logs={recorderLogs}
            onUpdatePreset={updatePreset}
            onRefreshConfig={refreshConfig}
            onOpenEpisodesLabeling={() => {
              setLabelMode('episodes')
              setTab('label')
            }}
            onToast={showToast}
          />
        )}
        {tab === 'dagger' && (
          <DaggerTab
            config={config}
            appState={appState}
            camTick={camTick}
            logs={daggerLogs}
            onUpdatePreset={updatePreset}
            onRefreshConfig={refreshConfig}
            onOpenEpisodesLabeling={() => {
              setLabelMode('episodes')
              setTab('label')
            }}
            onToast={showToast}
          />
        )}
        {tab === 'label' && (
          <UnifiedLabelingTab
            config={config}
            defaultRolloutGroup={deployForm.loggerLabel}
            defaultCollection={appState?.preset?.collection || config?.preset?.collection}
            initialMode={labelMode}
            onRefreshConfig={refreshConfig}
            onToast={showToast}
            theme={theme}
          />
        )}
        {tab === 'graphs' && (
          <BehaviorGraphsTab
            defaultGroup={deployForm.loggerLabel}
            onToast={showToast}
          />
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
