import React, { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, apiPost } from '../api'
import { BehaviorGraphGroupStatus, BehaviorGraphsStatusResponse } from '../types'

interface Props {
  defaultGroup?: string
  onToast: (msg: string, isErr?: boolean) => void
}

type LogEntry = { id: number; t: number; line: string }

export const BehaviorGraphsTab: React.FC<Props> = ({ defaultGroup, onToast }) => {
  const [status, setStatus] = useState<BehaviorGraphsStatusResponse | null>(null)
  const [selectedGroup, setSelectedGroup] = useState<string>(defaultGroup || '')
  const [featureMode, setFeatureMode] = useState<string>('auto')
  const [kClusters, setKClusters] = useState<number>(8)
  const [windowWidth, setWindowWidth] = useState<number>(5)
  const [windowStride, setWindowStride] = useState<number>(2)
  const [exportVideo, setExportVideo] = useState<boolean>(true)
  const [buildLogs, setBuildLogs] = useState<LogEntry[]>([])
  const [viewerLogs, setViewerLogs] = useState<LogEntry[]>([])
  const [showLogs, setShowLogs] = useState<boolean>(false)
  const [busy, setBusy] = useState<boolean>(false)
  const buildSeqRef = useRef(0)
  const viewerSeqRef = useRef(0)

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

  useEffect(() => {
    refreshStatus()
    const id = window.setInterval(refreshStatus, 2500)
    return () => window.clearInterval(id)
  }, [refreshStatus])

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
  const buildRunning = Boolean(status?.build_process?.running)
  const viewerRunning = Boolean(status?.viewer_process?.running)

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
        onToast(`Behavior Graphs viewer starting on ${status?.viewer_url || 'http://127.0.0.1:8793'}`)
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
              Export hardware rollouts into canonical layout, build unsupervised behavior graphs, and inspect failure transitions to guide HG-DAgger data collection.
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
            <button
              type="button"
              onClick={handleToggleViewer}
              disabled={busy || !status?.venv_ready}
              className={`px-3 py-1.5 rounded-xl text-xs font-bold border transition cursor-pointer disabled:opacity-50 ${
                viewerRunning
                  ? 'bg-rose-950/70 border-rose-700 text-rose-200 hover:bg-rose-900'
                  : 'bg-emerald-700 border-emerald-500 text-white hover:bg-emerald-600'
              }`}
            >
              {viewerRunning ? `Stop Viewer (:${status?.viewer_port ?? 8793})` : `Start Viewer (:${status?.viewer_port ?? 8793})`}
            </button>
            {viewerRunning && status?.viewer_url && (
              <a
                href={status.viewer_url}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-1.5 rounded-xl text-xs font-bold border border-sky-600/70 bg-sky-950/70 text-sky-200 hover:bg-sky-900 transition"
              >
                Open in New Tab ↗
              </a>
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
                  {g.name} ({g.total} rollouts · S:{g.counts?.success ?? 0} F:{g.counts?.fail ?? 0})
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
              <option value="auto">Auto (Policy DiTX → DINOv2 → State)</option>
              <option value="policy_embedding">Policy Embeddings (DiTX)</option>
              <option value="dino_patch">DINOv2 2×2 Patch Grid (Wrist MP4)</option>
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
            <span className="px-2 py-0.5 rounded-md bg-slate-900 border border-slate-700 text-slate-300 tabular-mono">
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
                Streamlit Viewer Log ({viewerRunning ? 'RUNNING' : 'STOPPED'})
              </div>
              <pre className="text-[11px] leading-relaxed text-slate-300 max-h-48 overflow-y-auto whitespace-pre-wrap font-mono">
                {viewerLogs.length > 0 ? viewerLogs.map((l) => l.line).join('\n') : '(viewer not started)'}
              </pre>
            </div>
          </div>
        )}
      </div>

      {viewerRunning && status?.viewer_url ? (
        <div className="rounded-2xl border border-[#23324d] overflow-hidden bg-[#0b1120]">
          <iframe
            title="Behavior Graphs Interactive Viewer"
            src={status.viewer_url}
            className="w-full h-[78vh] border-0"
          />
        </div>
      ) : (
        <div className="rounded-2xl border border-dashed border-[#23324d] bg-[#0e1526] p-8 text-center space-y-2">
          <div className="text-sm font-bold text-slate-200">Behavior Graphs Viewer is Stopped</div>
          <p className="text-xs text-slate-400 max-w-xl mx-auto">
            Click <strong>Export &amp; Build Graph</strong> to generate a graph from any rollout group, then click{' '}
            <strong>Start Viewer</strong> to explore behavior clusters, transition probabilities, and synchronized wrist videos right here.
          </p>
        </div>
      )}
    </div>
  )
}
