import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { apiGet, apiPost } from '../api'
import { BehaviorGraphGroupStatus, BehaviorGraphsStatusResponse } from '../types'

interface Props {
  defaultGroup?: string
  onToast: (msg: string, isErr?: boolean) => void
}

type LogEntry = { id: number; t: number; line: string }

const BAKED_VISION_LAYERS = new Set(['dinov3', 'dinov3_patch', 'dinov3_pooled', 'dino_patch', 'dino_pooled'])

export const BehaviorGraphsTab: React.FC<Props> = ({ defaultGroup, onToast }) => {
  const [status, setStatus] = useState<BehaviorGraphsStatusResponse | null>(null)
  const [selectedGroup, setSelectedGroup] = useState<string>(defaultGroup || '')
  const [featureMode, setFeatureMode] = useState<string>('auto')
  const [kClusters, setKClusters] = useState<number>(8)
  const [windowWidth, setWindowWidth] = useState<number>(5)
  const [windowStride] = useState<number>(2)
  const [exportVideo, setExportVideo] = useState<boolean>(true)
  const [buildLogs, setBuildLogs] = useState<LogEntry[]>([])
  const [viewerLogs, setViewerLogs] = useState<LogEntry[]>([])
  const [showLogs, setShowLogs] = useState<boolean>(false)
  const [busy, setBusy] = useState<boolean>(false)
  const [iframeKey, setIframeKey] = useState<number>(0)
  const buildSeqRef = useRef(0)
  const viewerSeqRef = useRef(0)
  const prevBuildRunningRef = useRef(false)

  const refreshStatus = useCallback(async () => {
    try {
      const res = await apiGet<BehaviorGraphsStatusResponse>('/api/behavior_graphs/status')
      setStatus(res)
      if (!selectedGroup && res.groups.length > 0) {
        const preferred = res.groups.find((g) => g.name === defaultGroup) || res.groups[0]
        setSelectedGroup(preferred.name)
      }
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }, [defaultGroup, onToast, selectedGroup])

  const viewerRunning = Boolean(status?.viewer_process?.running)
  const viewerReady = Boolean(status?.viewer_ready)
  const buildRunning = Boolean(status?.build_process?.running)

  // Poll faster (400ms) while Streamlit is booting so the iframe appears immediately once healthy
  useEffect(() => {
    refreshStatus()
    const intervalMs = viewerRunning && !viewerReady ? 400 : 2500
    const id = window.setInterval(refreshStatus, intervalMs)
    return () => window.clearInterval(id)
  }, [refreshStatus, viewerRunning, viewerReady])

  // Auto-reload iframe when a build finishes while the viewer is open
  useEffect(() => {
    if (prevBuildRunningRef.current && !buildRunning) {
      if (viewerRunning && viewerReady) {
        setIframeKey((k) => k + 1)
      }
    }
    prevBuildRunningRef.current = buildRunning
  }, [buildRunning, viewerRunning, viewerReady])

  useEffect(() => {
    let cancelled = false
    const poll = async () => {
      try {
        const [bRes, vRes] = await Promise.all([
          apiGet<{ seq: number; lines: LogEntry[] }>(`/api/logs/bg_build?since=${buildSeqRef.current}`),
          apiGet<{ seq: number; lines: LogEntry[] }>(`/api/logs/bg_viewer?since=${viewerSeqRef.current}`),
        ])
        if (cancelled) return
        if (bRes.seq < buildSeqRef.current) {
          setBuildLogs(bRes.lines)
          buildSeqRef.current = bRes.seq
        } else if (bRes.lines.length > 0) {
          setBuildLogs((prev) => [...prev.slice(-300), ...bRes.lines])
          buildSeqRef.current = bRes.seq
        }
        if (vRes.seq < viewerSeqRef.current) {
          setViewerLogs(vRes.lines)
          viewerSeqRef.current = vRes.seq
        } else if (vRes.lines.length > 0) {
          setViewerLogs((prev) => [...prev.slice(-300), ...vRes.lines])
          viewerSeqRef.current = vRes.seq
        }
      } catch {}
    }
    poll()
    const id = window.setInterval(poll, 700)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [])

  const activeGroup: BehaviorGraphGroupStatus | undefined = status?.groups.find((g) => g.name === selectedGroup)
  const hasOnlineEmbeddings = Boolean(
    activeGroup &&
      (activeGroup.online_embeddings_count > 0 ||
        activeGroup.exported_layers.some((l) => !BAKED_VISION_LAYERS.has(l)))
  )
  const dinov3Ready = Boolean(status?.dinov3_ready)
  const totalBuiltRuns = status?.total_built_runs ?? 0
  const selectedHasRuns = (activeGroup?.built_runs.length ?? 0) > 0
  const groupsWithRuns = useMemo(
    () => (status?.groups || []).filter((g) => g.built_runs.length > 0).map((g) => g.name),
    [status?.groups]
  )

  // If the user switches to a legacy group without DiTX embeddings, don't stay stuck on policy_embedding
  useEffect(() => {
    if (activeGroup && !hasOnlineEmbeddings && featureMode === 'policy_embedding') {
      setFeatureMode('auto')
    }
  }, [activeGroup, hasOnlineEmbeddings, featureMode])

  const viewerBaseUrl = useMemo(() => {
    const port = status?.viewer_port ?? 8793
    const host = typeof window !== 'undefined' && window.location.hostname ? window.location.hostname : '127.0.0.1'
    return `http://${host}:${port}`
  }, [status?.viewer_port])

  const iframeUrl = useMemo(() => {
    if (selectedHasRuns && selectedGroup) {
      return `${viewerBaseUrl}/?task=${encodeURIComponent(selectedGroup)}`
    }
    return viewerBaseUrl
  }, [viewerBaseUrl, selectedHasRuns, selectedGroup])

  const handleBuild = async () => {
    if (!selectedGroup) return
    setBusy(true)
    setShowLogs(true)
    try {
      await apiPost('/api/behavior_graphs/build', {
        group: selectedGroup,
        feature_mode: featureMode,
        k: kClusters,
        window_width: windowWidth,
        window_stride: windowStride,
        export_video: exportVideo,
      })
      onToast(`Started Behavior Graph build for ${selectedGroup} (${featureMode}, K=${kClusters})`)
      refreshStatus()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const handleToggleViewer = async () => {
    setBusy(true)
    try {
      if (viewerRunning) {
        await apiPost('/api/behavior_graphs/viewer/stop', {})
        onToast('Behavior Graphs viewer stopped')
      } else {
        await apiPost('/api/behavior_graphs/viewer/start', {})
        onToast(`Behavior Graphs viewer starting on ${viewerBaseUrl}`)
      }
      refreshStatus()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-[#23324d] bg-[#11192c] p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-extrabold text-white tracking-tight">Behavior Graphs — Rollout & Failure Analysis</h2>
            <p className="text-xs text-slate-400">
              Export hardware rollouts into canonical layout, build unsupervised behavior graphs (Policy DiTX, DINOv3, or State), and inspect failure transitions to guide HG-DAgger collection.
            </p>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <span
              className={`text-[11px] font-bold px-2.5 py-1 rounded-full border ${
                status?.venv_ready
                  ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                  : 'bg-amber-950/60 border-amber-700/70 text-amber-300'
              }`}
            >
              venv: {status?.venv_ready ? 'READY' : 'MISSING'}
            </span>
            <span
              className={`text-[11px] font-bold px-2.5 py-1 rounded-full border ${
                dinov3Ready
                  ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                  : 'bg-amber-950/60 border-amber-700/70 text-amber-300'
              }`}
              title="Frozen DINOv3 (vit_small_patch16_dinov3.lvd1689m via timm)"
            >
              DINOv3: {dinov3Ready ? 'READY' : 'INSTALLING/MISSING'}
            </span>
            <button
              type="button"
              onClick={handleToggleViewer}
              disabled={busy || !status?.venv_ready || (!viewerRunning && totalBuiltRuns === 0)}
              title={
                !viewerRunning && totalBuiltRuns === 0
                  ? "Noch kein Graph gebaut — zuerst 'Export & Build Graph' ausführen"
                  : undefined
              }
              className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                viewerRunning
                  ? 'bg-rose-950/70 border-rose-700 text-rose-200 hover:bg-rose-900'
                  : 'bg-emerald-700 border-emerald-500 text-white hover:bg-emerald-600'
              }`}
            >
              {viewerRunning
                ? `Stop Viewer (:${status?.viewer_port ?? 8793})`
                : totalBuiltRuns === 0
                  ? 'Start Viewer (Build Graph First)'
                  : `Start Viewer (${totalBuiltRuns} ${totalBuiltRuns === 1 ? 'Graph' : 'Graphs'})`}
            </button>
            {viewerRunning && viewerReady && (
              <>
                <button
                  type="button"
                  onClick={() => setIframeKey((k) => k + 1)}
                  className="px-2.5 py-1.5 rounded-xl text-xs font-bold border border-slate-600/80 bg-slate-900 text-slate-200 hover:bg-slate-800 transition cursor-pointer"
                  title="Reload embedded Streamlit viewer"
                >
                  ↻ Reload
                </button>
                <a
                  href={iframeUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="px-3 py-1.5 rounded-xl text-xs font-bold border border-sky-600/70 bg-sky-950/70 text-sky-200 hover:bg-sky-900 transition"
                >
                  Open in New Tab ↗
                </a>
              </>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-4">
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Rollout Group
            </label>
            <select
              value={selectedGroup}
              onChange={(e) => setSelectedGroup(e.target.value)}
              className="w-full rounded-xl bg-[#0b1120] border border-[#23324d] px-3 py-2 text-xs text-white"
            >
              {(status?.groups || []).map((g) => (
                <option key={g.name} value={g.name}>
                  {g.name} ({g.total} rollouts · S:{g.counts?.success ?? 0} F:{g.counts?.fail ?? 0} ·{' '}
                  {g.built_runs.length > 0 ? `${g.built_runs.length} Graph${g.built_runs.length > 1 ? 's' : ''}` : 'kein Graph'})
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-3">
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Feature Source
            </label>
            <select
              value={featureMode}
              onChange={(e) => setFeatureMode(e.target.value)}
              className="w-full rounded-xl bg-[#0b1120] border border-[#23324d] px-3 py-2 text-xs text-white"
            >
              <option value="auto">Auto (Policy DiTX → DINOv3 → State)</option>
              <option value="policy_embedding" disabled={!hasOnlineEmbeddings}>
                Policy Embeddings (DiTX){!hasOnlineEmbeddings ? ' — keine DiTX-Emb.' : ''}
              </option>
              <option value="dinov3_patch" disabled={!dinov3Ready}>
                DINOv3 2×2 Patch Grid (Wrist MP4){!dinov3Ready ? ' — nicht installiert' : ''}
              </option>
              <option value="state_dinov3" disabled={!dinov3Ready}>
                State + DINOv3 2×2 Patch Grid{!dinov3Ready ? ' — nicht installiert' : ''}
              </option>
              <option value="state_action">Proprioception + Actions</option>
              <option value="state">Proprioception Only</option>
            </select>
          </div>

          <div className="md:col-span-1">
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              K
            </label>
            <input
              type="number"
              min={2}
              max={32}
              value={kClusters}
              onChange={(e) => setKClusters(Number(e.target.value) || 8)}
              className="w-full rounded-xl bg-[#0b1120] border border-[#23324d] px-2.5 py-2 text-xs text-white tabular-mono"
            />
          </div>

          <div className="md:col-span-1">
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Win W
            </label>
            <input
              type="number"
              min={1}
              max={20}
              value={windowWidth}
              onChange={(e) => setWindowWidth(Number(e.target.value) || 5)}
              className="w-full rounded-xl bg-[#0b1120] border border-[#23324d] px-2.5 py-2 text-xs text-white tabular-mono"
            />
          </div>

          <div className="md:col-span-3 flex items-center gap-2">
            <label className="flex items-center gap-1.5 text-xs text-slate-300 select-none cursor-pointer">
              <input
                type="checkbox"
                checked={exportVideo}
                onChange={(e) => setExportVideo(e.target.checked)}
                className="rounded border-slate-600"
              />
              Wrist MP4
            </label>
            <button
              type="button"
              onClick={handleBuild}
              disabled={busy || buildRunning || !selectedGroup || !status?.venv_ready}
              className="flex-1 px-3 py-2 rounded-xl text-xs font-extrabold bg-sky-600 hover:bg-sky-500 text-white shadow transition cursor-pointer disabled:opacity-50"
            >
              {buildRunning ? 'Building…' : 'Export & Build Graph'}
            </button>
          </div>
        </div>

        {activeGroup && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] pt-1 border-t border-[#1d2a42]">
            <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-slate-300 tabular-mono">
              Rollouts: {activeGroup.total}
            </span>
            <span
              className={`px-2 py-0.5 rounded-md border tabular-mono ${
                hasOnlineEmbeddings
                  ? 'bg-emerald-950/50 border-emerald-700/60 text-emerald-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400'
              }`}
            >
              Online DiTX Emb: {activeGroup.online_embeddings_count}/{activeGroup.total}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-slate-300 tabular-mono">
              Exported Videos: {activeGroup.exported_videos}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-slate-300 tabular-mono">
              Layers: {activeGroup.exported_layers.length > 0 ? activeGroup.exported_layers.join(', ') : 'none yet'}
            </span>
            <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-sky-300 tabular-mono">
              Built Graphs: {activeGroup.built_runs.length > 0 ? activeGroup.built_runs.map((r) => r.name).join(', ') : 'none yet'}
            </span>
            <button
              type="button"
              onClick={() => setShowLogs((v) => !v)}
              className="ml-auto px-2 py-0.5 rounded-md border border-slate-700 text-slate-300 hover:text-white cursor-pointer"
            >
              {showLogs ? 'Hide Logs' : 'Show Build/Viewer Logs'}
            </button>
          </div>
        )}

        {activeGroup && !selectedHasRuns && totalBuiltRuns > 0 && (
          <div className="rounded-xl border border-amber-700/60 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
            Für <strong>{activeGroup.name}</strong> ist noch kein Behavior Graph gebaut (nutze{' '}
            <strong>Auto</strong>, <strong>DINOv3 2×2 Patch Grid</strong> oder <strong>Proprioception + Actions</strong> →{' '}
            <strong>Export &amp; Build Graph</strong>). Bereits im Viewer verfügbar:{' '}
            <span className="font-mono text-amber-100">{groupsWithRuns.join(', ')}</span>.
          </div>
        )}

        {showLogs && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
            <div className="rounded-xl bg-[#080d18] border border-[#1d2a42] p-2.5">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                Build Log ({buildRunning ? 'RUNNING' : 'IDLE'})
              </div>
              <pre className="text-[11px] leading-relaxed text-slate-300 max-h-48 overflow-y-auto whitespace-pre-wrap font-mono">
                {buildLogs.length > 0 ? buildLogs.map((l) => l.line).join('\n') : '(no build output yet)'}
              </pre>
            </div>
            <div className="rounded-xl bg-[#080d18] border border-[#1d2a42] p-2.5">
              <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                Streamlit Viewer Log ({viewerRunning ? (viewerReady ? 'READY' : 'STARTING…') : 'STOPPED'})
              </div>
              <pre className="text-[11px] leading-relaxed text-slate-300 max-h-48 overflow-y-auto whitespace-pre-wrap font-mono">
                {viewerLogs.length > 0 ? viewerLogs.map((l) => l.line).join('\n') : '(viewer not started)'}
              </pre>
            </div>
          </div>
        )}
      </div>

      {viewerRunning ? (
        viewerReady ? (
          <div className="rounded-2xl border border-[#23324d] overflow-hidden bg-[#0b1120]">
            <iframe
              key={`${iframeUrl}-${iframeKey}`}
              title="Behavior Graphs Interactive Viewer"
              src={iframeUrl}
              className="w-full h-[78vh] border-0"
            />
          </div>
        ) : (
          <div className="rounded-2xl border border-[#23324d] bg-[#0e1526] p-10 text-center space-y-2">
            <div className="text-sm font-bold text-sky-300 animate-pulse">
              Starting Behavior Graphs Streamlit Viewer (:{status?.viewer_port ?? 8793})…
            </div>
            <p className="text-xs text-slate-400 max-w-md mx-auto">
              Warte auf Health-Check von Streamlit (<code className="text-slate-300">/_stcore/health</code>), danach wird der Viewer automatisch eingeblendet.
            </p>
          </div>
        )
      ) : (
        <div className="rounded-2xl border border-dashed border-[#23324d] bg-[#0e1526] p-8 text-center space-y-2">
          <div className="text-sm font-bold text-slate-200">Behavior Graphs Viewer is Stopped</div>
          <p className="text-xs text-slate-400 max-w-xl mx-auto">
            {totalBuiltRuns > 0 ? (
              <>
                Bereits gebaute Graphen: <strong className="text-sky-300">{groupsWithRuns.join(', ')}</strong>. Klicke{' '}
                <strong>Start Viewer</strong>, um sie interaktiv zu erkunden, oder wähle oben eine Rollout-Gruppe und klicke{' '}
                <strong>Export &amp; Build Graph</strong>.
              </>
            ) : (
              <>
                Noch kein Behavior Graph gebaut. Wähle oben eine Rollout-Gruppe und klicke{' '}
                <strong>Export &amp; Build Graph</strong> — danach kannst du den interaktiven Viewer starten.
              </>
            )}
          </p>
        </div>
      )}
    </div>
  )
}
