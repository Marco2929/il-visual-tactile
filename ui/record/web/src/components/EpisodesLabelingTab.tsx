import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { apiGet, apiPost } from '../api'
import {
  CollectionStats,
  CollectionSummary,
  ConfigResponse,
  EpisodeDetailResponse,
  EpisodeListItem,
} from '../types'

interface Props {
  config: ConfigResponse | null
  defaultCollection?: string
  onRefreshConfig: () => Promise<void>
  onToast: (msg: string, isErr?: boolean) => void
}

export const EpisodesLabelingTab: React.FC<Props> = ({
  config,
  defaultCollection,
  onRefreshConfig,
  onToast,
}) => {
  const [collections, setCollections] = useState<CollectionSummary[]>([])
  const [collection, setCollection] = useState<string>('')
  const [episodes, setEpisodes] = useState<EpisodeListItem[]>([])
  const [stats, setStats] = useState<CollectionStats | null>(null)
  const [filter, setFilter] = useState<'all' | 'missing' | 'success' | 'failed'>('all')
  const [selectedName, setSelectedName] = useState<string>('')
  const [detail, setDetail] = useState<EpisodeDetailResponse | null>(null)

  const [status, setStatus] = useState<'success' | 'failed'>('success')
  const [boxhoehe, setBoxhoehe] = useState<string | null>(null)
  const [bauteil, setBauteil] = useState<string | null>(null)
  const [position, setPosition] = useState<string | null>(null)
  const [folienlage, setFolienlage] = useState<string | null>(null)
  const [notes, setNotes] = useState<string>('')
  const [newPart, setNewPart] = useState<string>('')
  const [saving, setSaving] = useState(false)

  const handleAddPart = async () => {
    const trimmed = newPart.trim()
    if (!trimmed) return
    try {
      const res = await apiPost<{ ok: boolean; part: { code: string; label: string } }>('/api/parts', { name: trimmed })
      setNewPart('')
      await onRefreshConfig()
      setBauteil(res.part.code)
      onToast(`Added part: ${res.part.label}`)
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const vocab = config?.vocabulary

  const loadCollections = useCallback(async () => {
    try {
      const res = await apiGet<{ ok: boolean; collections: CollectionSummary[] }>('/api/collections')
      setCollections(res.collections)
      if (!collection && res.collections.length > 0) {
        const match = defaultCollection && res.collections.find((c) => c.name === defaultCollection)
        setCollection((match || res.collections[0]).name)
      }
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }, [collection, defaultCollection, onToast])

  const loadEpisodes = useCallback(
    async (col: string, preserveSelection = true) => {
      if (!col) return
      try {
        const res = await apiGet<{
          ok: boolean
          stats: CollectionStats
          episodes: EpisodeListItem[]
        }>(`/api/collections/${encodeURIComponent(col)}/episodes`)
        setEpisodes(res.episodes)
        setStats(res.stats)
        if (!preserveSelection || !res.episodes.some((e) => e.name === selectedName)) {
          const firstMissing = res.episodes.find((e) => !e.complete_labels)
          setSelectedName((firstMissing || res.episodes[0])?.name || '')
        }
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [selectedName, onToast],
  )

  const loadDetail = useCallback(
    async (col: string, ep: string) => {
      if (!col || !ep) {
        setDetail(null)
        return
      }
      try {
        const d = await apiGet<EpisodeDetailResponse>(
          `/api/collections/${encodeURIComponent(col)}/episodes/${encodeURIComponent(ep)}`,
        )
        setDetail(d)
        setStatus(d.status === 'failed' ? 'failed' : 'success')
        setBoxhoehe(d.labels.boxhoehe ?? null)
        setBauteil(d.labels.bauteil ?? null)
        setPosition(d.labels.position ?? null)
        setFolienlage(d.labels.folienlage ?? null)
        setNotes(d.labels.notes || '')
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [onToast],
  )

  useEffect(() => {
    loadCollections()
  }, [loadCollections])

  useEffect(() => {
    if (collection) loadEpisodes(collection, false)
  }, [collection])

  useEffect(() => {
    if (collection && selectedName) loadDetail(collection, selectedName)
  }, [collection, selectedName, loadDetail])

  const filteredEpisodes = useMemo(() => {
    return episodes.filter((e) => {
      if (filter === 'missing') return !e.complete_labels
      if (filter === 'success') return e.status === 'success'
      if (filter === 'failed') return e.status === 'failed'
      return true
    })
  }, [episodes, filter])

  const handleSave = async (advanceNextMissing: boolean) => {
    if (!collection || !selectedName) return
    setSaving(true)
    try {
      const res = await apiPost<{
        ok: boolean
        episode: string
        collection_data: { stats: CollectionStats; episodes: EpisodeListItem[] }
      }>(`/api/collections/${encodeURIComponent(collection)}/episodes/${encodeURIComponent(selectedName)}/label`, {
        status,
        boxhoehe,
        bauteil,
        position,
        folienlage,
        notes,
      })
      setEpisodes(res.collection_data.episodes)
      setStats(res.collection_data.stats)
      if (res.episode !== selectedName) {
        setSelectedName(res.episode)
      } else {
        await loadDetail(collection, res.episode)
      }
      onToast(`Saved: ${res.episode}`)
      loadCollections()
      onRefreshConfig()

      if (advanceNextMissing) {
        const next = res.collection_data.episodes.find(
          (e) => !e.complete_labels && e.name !== res.episode,
        )
        if (next) setSelectedName(next.name)
      }
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setSaving(false)
    }
  }

  // Keyboard shortcuts: S / F for status, Ctrl+Enter to Save & Next Missing
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (e.ctrlKey && e.key === 'Enter') {
        e.preventDefault()
        handleSave(true)
        return
      }
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      const k = e.key.toLowerCase()
      if (k === 's') setStatus('success')
      else if (k === 'f') setStatus('failed')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const previewQuery = detail ? `${encodeURIComponent(detail.episode)}&ts=${encodeURIComponent(detail.labels.updated_at || '')}` : ''

  return (
    <div className="space-y-4">
      {/* Collection Selector + Stats */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 flex-wrap">
          <div>
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Recorded Collection (/mnt/data/data & local)
            </label>
            <select
              value={collection}
              onChange={(e) => setCollection(e.target.value)}
              className="bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs font-bold text-slate-100 tabular-mono min-w-[280px]"
            >
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.total} eps, {c.missing_labels} missing labels)
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            onClick={() => {
              loadCollections()
              if (collection) loadEpisodes(collection, true)
            }}
            className="mt-4 px-3 py-2 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 border border-slate-700 cursor-pointer"
          >
            Refresh
          </button>
        </div>

        {stats && (
          <div className="flex flex-wrap items-center gap-3 tabular-mono">
            <div className="px-3.5 py-2 rounded-xl bg-[#0b1120] border border-slate-800">
              <div className="text-[10px] text-slate-400 uppercase">Labelled</div>
              <div className="text-lg font-extrabold text-emerald-400">
                {stats.labelled}/{stats.total}
              </div>
            </div>
            <div className="px-3 py-2 rounded-xl bg-[#0b1120] border border-slate-800 text-xs space-x-3">
              <span className="text-emerald-400 font-bold">Success: {stats.success}</span>
              <span className="text-red-400 font-bold">Failed: {stats.failed}</span>
              <span className="text-sky-400 font-bold">Missing: {stats.missing_labels}</span>
            </div>
          </div>
        )}
      </div>

      {/* Main Split: Left Episode List (4 cols) + Right Preview & Form (8 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-4 bg-[#131c31] rounded-2xl border border-[#23324d] p-3 shadow-lg space-y-3">
          <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
            {(
              [
                ['all', 'All'],
                ['missing', `Missing (${stats?.missing_labels ?? 0})`],
                ['success', 'Success'],
                ['failed', 'Failed'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setFilter(k)}
                className={`flex-1 py-1.5 px-2 rounded-lg text-[11px] font-bold cursor-pointer ${
                  filter === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="space-y-1.5 max-h-[620px] overflow-y-auto pr-1">
            {filteredEpisodes.map((ep) => {
              const active = ep.name === selectedName
              const l = ep.labels
              const condText =
                l?.boxhoehe || l?.bauteil || l?.position || l?.folienlage
                  ? [l.boxhoehe || '?', l.bauteil || '?', l.position || '?', l.folienlage || '?'].join(' · ')
                  : 'No condition labels'
              return (
                <button
                  key={ep.name}
                  type="button"
                  onClick={() => setSelectedName(ep.name)}
                  className={`w-full text-left px-3 py-2.5 rounded-xl border transition cursor-pointer ${
                    active
                      ? 'bg-sky-950/50 border-sky-500'
                      : 'bg-[#0b1120]/70 border-slate-800/90 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2 text-xs font-bold tabular-mono text-slate-100">
                      <span
                        className={`w-2.5 h-2.5 rounded-full ${
                          ep.status === 'success'
                            ? 'bg-emerald-400'
                            : ep.status === 'failed'
                              ? 'bg-red-400'
                              : 'bg-amber-400'
                        }`}
                      />
                      {ep.name}
                    </span>
                    <span
                      className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                        ep.complete_labels
                          ? 'bg-emerald-950/60 text-emerald-300'
                          : 'bg-amber-950/80 text-amber-300'
                      }`}
                    >
                      {ep.complete_labels ? l.code || 'OK' : 'INCOMPLETE'}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400 truncate mt-1">{condText}</div>
                </button>
              )
            })}
            {filteredEpisodes.length === 0 && (
              <div className="text-center text-xs text-slate-500 py-8">No matching episodes.</div>
            )}
          </div>
        </div>

        {/* Right: Front Camera Previews (First & Last) + Condition Label Form */}
        <div className="lg:col-span-8 space-y-4">
          {detail ? (
            <>
              <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-extrabold text-white tabular-mono">
                      {detail.collection} / {detail.episode}
                    </h3>
                    <div className="text-xs text-slate-400 tabular-mono mt-0.5">
                      Code: {detail.labels.code || 'incomplete'} • SVO2:{' '}
                      {detail.svo2_mb !== null ? `${detail.svo2_mb} MB` : 'mock/extracted'} •{' '}
                      {detail.extracted ? 'front_rgb ✓' : 'raw'}
                    </div>
                  </div>
                  <span
                    className={`px-2.5 py-1 rounded-full text-xs font-bold border ${
                      detail.status === 'success'
                        ? 'bg-emerald-950/60 border-emerald-700/70 text-emerald-300'
                        : 'bg-red-950/60 border-red-700/70 text-red-300'
                    }`}
                  >
                    {detail.status.toUpperCase()}
                  </span>
                </div>

                {/* First & Last Front-Camera Previews side-by-side */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-slate-300">First Frame (Front Camera)</div>
                    <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[16/9] border border-slate-800 flex items-center justify-center">
                      {detail.has_start_preview ? (
                        <img
                          src={`/api/collections/${encodeURIComponent(detail.collection)}/episodes/${encodeURIComponent(detail.episode)}/preview/start.jpg?v=${previewQuery}`}
                          alt="First Front Camera Frame"
                          className="w-full h-full object-contain block"
                        />
                      ) : (
                        <span className="text-xs text-slate-500">No start preview available</span>
                      )}
                    </div>
                  </div>
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-slate-300">Last Frame (Front Camera)</div>
                    <div className="rounded-xl overflow-hidden bg-[#0b1120] aspect-[16/9] border border-slate-800 flex items-center justify-center">
                      {detail.has_end_preview ? (
                        <img
                          src={`/api/collections/${encodeURIComponent(detail.collection)}/episodes/${encodeURIComponent(detail.episode)}/preview/end.jpg?v=${previewQuery}`}
                          alt="Last Front Camera Frame"
                          className="w-full h-full object-contain block"
                        />
                      ) : (
                        <span className="text-xs text-slate-500">No end preview available</span>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Labeling Form */}
              <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-4">
                <div>
                  <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                    Episode Outcome (Keys S / F)
                  </label>
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setStatus('success')}
                      className={`py-2.5 px-3 rounded-xl border text-xs font-extrabold transition cursor-pointer ${
                        status === 'success'
                          ? 'bg-emerald-600 border-emerald-400 text-white'
                          : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      [S] Success (_success)
                    </button>
                    <button
                      type="button"
                      onClick={() => setStatus('failed')}
                      className={`py-2.5 px-3 rounded-xl border text-xs font-extrabold transition cursor-pointer ${
                        status === 'failed'
                          ? 'bg-red-600 border-red-400 text-white'
                          : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                      }`}
                    >
                      [F] Failed (_failed)
                    </button>
                  </div>
                </div>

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
                          onClick={() => setBoxhoehe(bh.code)}
                          className={`py-2 px-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                            boxhoehe === bh.code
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
                          onClick={() => setBauteil(bt.code)}
                          className={`px-3 py-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                            bauteil === bt.code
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
                          onClick={() => setPosition(p.code)}
                          className={`py-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                            position === p.code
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
                      Foil Layer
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
                          onClick={() => setFolienlage(fl.code)}
                          className={`py-2 px-2 rounded-lg text-xs font-bold transition cursor-pointer ${
                            folienlage === fl.code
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
                    Notes
                  </label>
                  <input
                    type="text"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Optional notes for this episode..."
                    className="w-full bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="text-[11px] text-slate-500 tabular-mono">
                    {detail.labels.recorded_at ? `Recorded: ${detail.labels.recorded_at}` : 'Legacy / unlabelled'}
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => handleSave(false)}
                      className="px-4 py-2 rounded-xl text-xs font-bold bg-slate-700 hover:bg-slate-600 text-white cursor-pointer disabled:opacity-50"
                    >
                      Save
                    </button>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => handleSave(true)}
                      className="px-4 py-2 rounded-xl text-xs font-extrabold bg-emerald-600 hover:bg-emerald-500 text-white shadow cursor-pointer disabled:opacity-50"
                    >
                      Save & Next Missing (Ctrl+Enter)
                    </button>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-8 text-center text-sm text-slate-400">
              Select an episode on the left.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
