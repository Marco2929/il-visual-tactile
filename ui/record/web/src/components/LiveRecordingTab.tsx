import React, { useMemo, useState } from 'react'
import { apiPost } from '../api'
import { AppStateResponse, ConfigResponse, RecordingPreset } from '../types'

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
  onOpenEpisodes: () => void
  onToast: (msg: string, isErr?: boolean) => void
}

export const LiveRecordingTab: React.FC<Props> = ({
  config,
  appState,
  camTick,
  logs,
  onUpdatePreset,
  onRefreshConfig,
  onOpenEpisodes,
  onToast,
}) => {
  const [customCol, setCustomCol] = useState('')
  const [newPart, setNewPart] = useState('')
  const [busy, setBusy] = useState(false)
  const [showLogs, setShowLogs] = useState(false)

  const handleAddPart = async () => {
    const trimmed = newPart.trim()
    if (!trimmed) return
    try {
      const res = await apiPost<{ ok: boolean; part: { code: string; label: string } }>('/api/parts', { name: trimmed })
      setNewPart('')
      await onRefreshConfig()
      await onUpdatePreset({ bauteil: res.part.code })
      onToast(`Added part: ${res.part.label}`)
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const rec = appState?.recorder
  const state = rec?.online ? rec.state : 'OFFLINE'
  const heroCls = STATE_HERO[state] || STATE_HERO.OFFLINE
  const preset = appState?.preset ?? config?.preset
  const vocab = config?.vocabulary
  const collections = config?.collections ?? []

  const derivedCode = useMemo(() => {
    if (!preset || !vocab) return 'incomplete'
    const bh = vocab.boxhoehe.find((x) => x.code === preset.boxhoehe)?.short
    const bt = vocab.bauteil.find((x) => x.code === preset.bauteil)?.short
    if (!bh || !bt || !preset.position || !preset.folienlage) return 'incomplete'
    return `${bh}-${bt}-${preset.position}-${preset.folienlage}`
  }, [preset, vocab])

  const startRecorder = async (mode: 'hardware' | 'mock', auto = true) => {
    setBusy(true)
    try {
      await apiPost('/api/recorder/start', {
        mode,
        collection: preset?.collection || 'test_collection',
        auto,
      })
      onToast(mode === 'mock' ? 'Mock Recorder started' : 'Hardware record.py started in ros2_dev')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const stopRecorder = async () => {
    setBusy(true)
    try {
      await apiPost('/api/recorder/stop', {})
      onToast('Recorder stopped cleanly')
      onRefreshConfig()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const triggerVivePress = async () => {
    try {
      await apiPost('/api/mock/vive_press', {})
      onToast('Simulated Vive Tracker button press')
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const checks = [
    ['Arm Joints', rec?.checks?.arm_ready],
    ['Wrist Camera', rec?.checks?.wrist_live],
    ['Fingertip F/T', rec?.checks?.ft_live],
    ['Hand Joints', rec?.checks?.hand_joints_live],
    ['Hand Action', rec?.checks?.hand_action_live],
    ['Arm Action', rec?.checks?.arm_action_live],
  ] as const

  const lastEp = appState?.last_episode
  const isMock = rec?.online && rec?.mode === 'mock'

  return (
    <div className="space-y-4">
      {/* Top Row: Live Recorder Hero Banner + Control Card */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div
          className={`lg:col-span-7 rounded-2xl bg-gradient-to-br ${heroCls} border-2 px-6 py-5 shadow-xl flex items-center justify-between gap-6`}
        >
          <div className="min-w-0">
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">
              VIVE TRACKER RECORDER STATE
            </div>
            <div className="text-2xl sm:text-4xl font-extrabold tracking-tight text-white truncate mt-0.5">
              {state === 'RECORDING' ? '● RECORDING' : state}
            </div>
            <div className="text-xs sm:text-sm text-white/85 mt-2 tabular-mono truncate">
              {rec?.online
                ? `Collection: ${rec.collection}  •  Active Labels: ${derivedCode}`
                : 'Launch record.py in ros2_dev via Vive Tracker workflow or start here:'}
            </div>
            {!rec?.online && (
              <div className="flex flex-wrap gap-2 mt-3">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => startRecorder('hardware')}
                  className="px-3.5 py-1.5 rounded-lg text-xs font-bold bg-emerald-600 hover:bg-emerald-500 text-white shadow cursor-pointer"
                >
                  ▶ Start Hardware record.py
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => startRecorder('mock', true)}
                  className="px-3.5 py-1.5 rounded-lg text-xs font-bold bg-sky-600 hover:bg-sky-500 text-white shadow cursor-pointer"
                >
                  ▶ Start Mock Demo (Auto-Cycle)
                </button>
              </div>
            )}
            {isMock && (
              <div className="flex flex-wrap gap-2 mt-3">
                <button
                  type="button"
                  onClick={triggerVivePress}
                  className="px-3.5 py-1.5 rounded-lg text-xs font-extrabold bg-white/15 hover:bg-white/25 text-white border border-white/30 cursor-pointer"
                >
                  Simulate Vive Button (Next State)
                </button>
              </div>
            )}
          </div>
          <div className="text-right shrink-0">
            <div className="text-[11px] font-bold uppercase tracking-[0.12em] text-white/75">Next Episode</div>
            <div className="text-3xl sm:text-4xl font-extrabold text-white tabular-mono whitespace-nowrap">
              {rec?.episode_idx !== undefined ? `#${String(rec.episode_idx).padStart(3, '0')}` : '--'}
            </div>
            <div className="text-[11px] text-white/75 tabular-mono mt-1">
              {lastEp ? `Last: ${lastEp.episode}` : 'No episode yet'}
            </div>
          </div>
        </div>

        {/* Right Quick Controls & Pre-Flight Readiness */}
        <div className="lg:col-span-5 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-xl flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-200">Pre-Flight Sensor Readiness</span>
            <span className="text-[11px] text-slate-400 tabular-mono">
              Button 3 • {rec?.online ? 'LIVE' : 'STANDBY'}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2 text-[11px] font-semibold">
            {checks.map(([label, ok]) => (
              <div
                key={label}
                className={`px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 ${
                  ok
                    ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                    : 'bg-[#0b1120] border-slate-800 text-slate-400'
                }`}
              >
                <span className={`w-2 h-2 rounded-full ${ok ? 'bg-emerald-400' : 'bg-slate-600'}`} />
                <span className="truncate">{label}</span>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <button
              type="button"
              onClick={onOpenEpisodes}
              className="px-3 py-1.5 rounded-lg text-xs font-bold bg-sky-600 hover:bg-sky-500 text-white cursor-pointer"
            >
              Review & Label Episodes →
            </button>
            <div className="flex items-center gap-2">
              {appState?.proc?.running ? (
                <button
                  type="button"
                  disabled={busy}
                  onClick={stopRecorder}
                  className="px-3 py-1.5 rounded-lg text-xs font-bold bg-red-600 hover:bg-red-500 text-white cursor-pointer"
                >
                  Stop Recorder
                </button>
              ) : (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => startRecorder('mock', false)}
                  className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-700 hover:bg-slate-600 text-slate-200 cursor-pointer"
                >
                  Manual Mock
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Main Grid: Active Recording Labels (Left 7 cols) + Live / Latest Front Camera Preview (Right 5 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Live Preset / Recording Label Setter */}
        <div className="lg:col-span-7 bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-100">Active Recording Labels (Applied on Next Vive Trigger)</h3>
              <p className="text-xs text-slate-400">
                Change height, part, position, or layer anytime between takes — written directly to labels.json.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-xs font-extrabold tabular-mono bg-sky-950/60 border border-sky-600/70 text-sky-300 shrink-0">
              {derivedCode}
            </span>
          </div>

          {/* Collection Selector / New Folder */}
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-end">
            <div className="sm:col-span-7">
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                Target Collection (FOLDER_NAME)
              </label>
              <select
                value={preset?.collection || ''}
                onChange={(e) => onUpdatePreset({ collection: e.target.value })}
                className="w-full bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs font-semibold text-slate-100 tabular-mono"
              >
                {collections.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.total} eps)
                  </option>
                ))}
                {preset?.collection && !collections.some((c) => c.name === preset.collection) && (
                  <option value={preset.collection}>{preset.collection} (new)</option>
                )}
              </select>
            </div>
            <div className="sm:col-span-5 flex gap-1.5">
              <input
                type="text"
                value={customCol}
                onChange={(e) => setCustomCol(e.target.value)}
                placeholder="Or new collection name..."
                className="flex-1 bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100"
              />
              <button
                type="button"
                onClick={() => {
                  if (!customCol.trim()) return
                  onUpdatePreset({ collection: customCol.trim() })
                  setCustomCol('')
                  onToast(`Collection set to ${customCol.trim()}`)
                }}
                className="px-3 py-2 rounded-xl text-xs font-bold bg-slate-700 hover:bg-slate-600 text-slate-200 cursor-pointer"
              >
                Set
              </button>
            </div>
          </div>

          {/* Condition Pills */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                Box Height
              </label>
              <div className="grid grid-cols-3 gap-1.5 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
                {(vocab?.boxhoehe ?? [
                  { code: 'mitte', label: 'middle' },
                  { code: 'oben', label: 'upper' },
                  { code: 'unten', label: 'lower' },
                ]).map((bh) => (
                  <button
                    key={bh.code}
                    type="button"
                    onClick={() => onUpdatePreset({ boxhoehe: bh.code })}
                    className={`py-2 px-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                      preset?.boxhoehe === bh.code
                        ? 'bg-indigo-600 text-white shadow'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    {bh.code}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                Part
              </label>
              <div className="flex flex-wrap gap-1.5 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
                {(vocab?.bauteil ?? [
                  { code: 'a_saeule', label: 'A-Säule' },
                  { code: 'b_saeule', label: 'B-Säule' },
                  { code: 'heckleuchte', label: 'Heckleuchte' },
                ]).map((bt) => (
                  <button
                    key={bt.code}
                    type="button"
                    onClick={() => onUpdatePreset({ bauteil: bt.code })}
                    className={`px-3 py-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                      preset?.bauteil === bt.code
                        ? 'bg-sky-600 text-white shadow'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    {bt.label}
                  </button>
                ))}
              </div>
              <div className="flex gap-1.5 mt-1.5">
                <input
                  type="text"
                  value={newPart}
                  onChange={(e) => setNewPart(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      handleAddPart()
                    }
                  }}
                  placeholder="Add new part name..."
                  className="flex-1 bg-[#0b1120] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                />
                <button
                  type="button"
                  onClick={handleAddPart}
                  className="px-2.5 py-1.5 rounded-lg text-xs font-bold bg-slate-700 hover:bg-slate-600 text-slate-200 cursor-pointer"
                >
                  + Add
                </button>
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                Box Position
              </label>
              <div className="grid grid-cols-5 gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
                {(vocab?.position ?? [
                  { code: 'P1', label: 'center' },
                  { code: 'P2', label: 'front left' },
                  { code: 'P3', label: 'front right' },
                  { code: 'P4', label: 'rear left' },
                  { code: 'P5', label: 'rear right' },
                ]).map((p) => (
                  <button
                    key={p.code}
                    type="button"
                    title={p.label}
                    onClick={() => onUpdatePreset({ position: p.code })}
                    className={`py-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                      preset?.position === p.code
                        ? 'bg-sky-600 text-white shadow'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    {p.code}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                Foil Layer (L1 Top → L3 Bottom)
              </label>
              <div className="grid grid-cols-3 gap-1.5 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
                {(vocab?.folienlage ?? [
                  { code: 'L1', label: 'top' },
                  { code: 'L2', label: 'middle' },
                  { code: 'L3', label: 'bottom' },
                ]).map((fl) => (
                  <button
                    key={fl.code}
                    type="button"
                    title={fl.label}
                    onClick={() => onUpdatePreset({ folienlage: fl.code })}
                    className={`py-2 px-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                      preset?.folienlage === fl.code
                        ? 'bg-emerald-600 text-white shadow'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800'
                    }`}
                  >
                    {fl.code}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div>
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Notes (Optional)
            </label>
            <input
              type="text"
              value={preset?.notes ?? ''}
              onChange={(e) => onUpdatePreset({ notes: e.target.value })}
              placeholder="Optional take note (lighting, foil condition, gloves...)"
              className="w-full bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
            />
          </div>
        </div>

        {/* Right Column: Live Front Feed (Mock) + Latest Episode First/Last Front Camera Previews */}
        <div className="lg:col-span-5 space-y-4">
          {isMock && (
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-2.5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-100">Live Mock Front Camera (ZED)</h3>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-950/80 border border-amber-500/70 text-amber-300">
                  MOCK STREAM
                </span>
              </div>
              <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[16/9] border border-slate-800">
                <img
                  src={`/api/live/front.jpg?t=${camTick}`}
                  alt="Mock ZED Feed"
                  className="w-full h-full object-contain block"
                />
              </div>
            </div>
          )}

          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-100">Latest Recorded Episode</h3>
              {lastEp && (
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${
                    lastEp.status === 'success'
                      ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                      : 'bg-red-950/60 border-red-700/70 text-red-300'
                  }`}
                >
                  {lastEp.episode} ({lastEp.status.toUpperCase()})
                </span>
              )}
            </div>

            {lastEp ? (
              <div className="grid grid-cols-2 gap-2.5">
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-slate-400">First Frame (Front)</div>
                  <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[16/9] border border-slate-800">
                    <img
                      src={`/api/collections/${encodeURIComponent(lastEp.collection)}/episodes/${encodeURIComponent(lastEp.episode)}/preview/start.jpg?t=${encodeURIComponent(lastEp.episode)}`}
                      alt="First Frame"
                      className="w-full h-full object-contain block"
                    />
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-slate-400">Last Frame (Front)</div>
                  <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[16/9] border border-slate-800">
                    <img
                      src={`/api/collections/${encodeURIComponent(lastEp.collection)}/episodes/${encodeURIComponent(lastEp.episode)}/preview/end.jpg?t=${encodeURIComponent(lastEp.episode)}`}
                      alt="Last Frame"
                      className="w-full h-full object-contain block"
                    />
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-xl bg-[#0b1120] border border-slate-800 p-6 text-center text-xs text-slate-400">
                First and last front camera images appear here automatically after an episode stops.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Collapsible Recorder Console */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] overflow-hidden shadow-lg">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-800/80">
          <button
            type="button"
            onClick={() => setShowLogs(!showLogs)}
            className="text-xs font-bold text-slate-200 hover:text-white cursor-pointer"
          >
            {showLogs ? '▼' : '▶'} Recorder Console ({logs.length} lines)
          </button>
          <span className="text-[11px] text-slate-500 tabular-mono">
            {appState?.proc?.running ? `RUNNING (${appState.proc.mode})` : 'IDLE'}
          </span>
        </div>
        {showLogs && (
          <pre className="p-3 bg-[#090e1a] text-[11px] leading-relaxed text-slate-300 tabular-mono max-h-52 overflow-y-auto whitespace-pre-wrap">
            {logs.slice(-120).map((l) => l.line).join('\n') || 'No recorder log output yet.'}
          </pre>
        )}
      </div>
    </div>
  )
}
