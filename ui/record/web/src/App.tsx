import React, { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, apiPost } from './api'
import { EpisodesLabelingTab } from './components/EpisodesLabelingTab'
import { LiveRecordingTab } from './components/LiveRecordingTab'
import { AppStateResponse, ConfigResponse, RecordingPreset } from './types'

type TabId = 'live' | 'episodes'

export default function App() {
  const [tab, setTab] = useState<TabId>('live')
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return localStorage.getItem('rec_theme') === 'light' ? 'light' : 'dark'
    } catch {
      return 'dark'
    }
  })
  const [config, setConfig] = useState<ConfigResponse | null>(null)
  const [appState, setAppState] = useState<AppStateResponse | null>(null)
  const [camTick, setCamTick] = useState<number>(Date.now())
  const [logs, setLogs] = useState<Array<{ id: number; t: number; line: string }>>([])
  const [toast, setToast] = useState<{ msg: string; isErr: boolean } | null>(null)
  const logSeqRef = useRef(0)
  const toastTimerRef = useRef<number | null>(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('rec_theme', theme)
    } catch {}
  }, [theme])

  const showToast = useCallback((msg: string, isErr = false) => {
    setToast({ msg, isErr })
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current)
    toastTimerRef.current = window.setTimeout(() => setToast(null), 4000)
  }, [])

  const loadConfig = useCallback(async () => {
    try {
      const cfg = await apiGet<ConfigResponse>('/api/config')
      setConfig(cfg)
    } catch (e) {
      showToast((e as Error).message, true)
    }
  }, [showToast])

  useEffect(() => {
    loadConfig()
  }, [loadConfig])

  useEffect(() => {
    let cancelled = false
    const tick = async () => {
      try {
        const st = await apiGet<AppStateResponse>('/api/state')
        if (!cancelled) setAppState(st)
      } catch {}
    }
    tick()
    const id = window.setInterval(tick, tab === 'live' ? 350 : 900)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [tab])

  useEffect(() => {
    if (tab !== 'live') return
    const id = window.setInterval(() => setCamTick(Date.now()), 250)
    return () => window.clearInterval(id)
  }, [tab])

  useEffect(() => {
    let cancelled = false
    const pollLogs = async () => {
      try {
        const res = await apiGet<{ seq: number; lines: Array<{ id: number; t: number; line: string }> }>(
          `/api/logs?since=${logSeqRef.current}`,
        )
        if (cancelled) return
        if (res.seq < logSeqRef.current) {
          setLogs(res.lines)
          logSeqRef.current = res.seq
        } else if (res.lines.length > 0) {
          setLogs((prev) => [...prev.slice(-300), ...res.lines])
          logSeqRef.current = res.seq
        }
      } catch {}
    }
    pollLogs()
    const id = window.setInterval(pollLogs, 400)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [])

  const handleUpdatePreset = useCallback(
    async (patch: Partial<RecordingPreset>) => {
      try {
        const res = await apiPost<{ ok: boolean; preset: RecordingPreset }>('/api/preset', patch)
        setConfig((prev) => (prev ? { ...prev, preset: res.preset } : prev))
        setAppState((prev) => (prev ? { ...prev, preset: res.preset } : prev))
      } catch (e) {
        showToast((e as Error).message, true)
      }
    },
    [showToast],
  )

  const rec = appState?.recorder
  const recState = rec?.online ? rec.state : 'OFFLINE'
  const isRunning = Boolean(appState?.proc?.running || rec?.online)

  return (
    <div className="min-h-screen flex flex-col">
      {/* Persistent Header */}
      <header className="sticky top-0 z-40 backdrop-blur-md bg-[#0b1120]/90 border-b border-[#23324d] px-4 sm:px-6 py-3">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-4 flex-wrap">
            <div className="flex items-center gap-2.5">
              <div className="w-2.5 h-2.5 rounded-full bg-emerald-400 shadow-[0_0_10px_#34d399]" />
              <span className="text-sm font-extrabold tracking-tight text-white">Record Dashboard</span>
              <span className="text-[11px] tabular-mono px-2 py-0.5 rounded-md bg-slate-800 text-slate-400 border border-slate-700">
                :8792
              </span>
            </div>

            <nav className="flex items-center gap-1 bg-[#131c31] p-1 rounded-xl border border-[#23324d]">
              {(
                [
                  ['live', 'Live Recording & Labels'],
                  ['episodes', 'Episodes & Labeling'],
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
            <div className="hidden md:flex items-center gap-1.5 text-[11px] font-semibold">
              <span
                className={`px-2.5 py-1 rounded-full border ${
                  recState === 'RECORDING'
                    ? 'bg-red-950/60 border-red-700/70 text-red-300'
                    : recState === 'OFFLINE'
                      ? 'bg-slate-900 border-slate-700 text-slate-400'
                      : 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                }`}
              >
                Recorder: {recState}
              </span>
              <span
                className={`px-2.5 py-1 rounded-full border ${
                  rec?.mode === 'mock'
                    ? 'bg-amber-950/80 border-amber-500/70 text-amber-300'
                    : rec?.mode === 'hardware' && rec.online
                      ? 'bg-sky-950/60 border-sky-600/70 text-sky-300'
                      : 'bg-slate-900 border-slate-700 text-slate-400'
                }`}
              >
                Mode: {rec?.online ? (rec.mode || 'hardware').toUpperCase() : 'IDLE'}
              </span>
              <span className="px-2.5 py-1 rounded-full border bg-slate-900 border-slate-700 text-slate-300 tabular-mono">
                Ep #{rec?.episode_idx ?? '-'}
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

            {isRunning && appState?.proc?.running && (
              <button
                type="button"
                onClick={async () => {
                  try {
                    await apiPost('/api/recorder/stop', {})
                    showToast('Recorder stopped cleanly')
                  } catch (e) {
                    showToast((e as Error).message, true)
                  }
                }}
                className="px-3.5 py-2 rounded-xl text-xs font-extrabold bg-red-600 hover:bg-red-500 text-white shadow border border-red-400/50 transition cursor-pointer"
              >
                Stop Recorder
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto p-4 sm:p-5">
        {tab === 'live' && (
          <LiveRecordingTab
            config={config}
            appState={appState}
            camTick={camTick}
            logs={logs}
            onUpdatePreset={handleUpdatePreset}
            onRefreshConfig={loadConfig}
            onOpenEpisodes={() => setTab('episodes')}
            onToast={showToast}
          />
        )}
        {tab === 'episodes' && (
          <EpisodesLabelingTab
            config={config}
            defaultCollection={appState?.recorder?.collection || config?.preset?.collection}
            onRefreshConfig={loadConfig}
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
