import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { apiGet, apiPost } from '../api'
import {
  CollectionSummary,
  ConfigResponse,
  EpisodeDetailResponse,
  EpisodeListItem,
  RecordingPreset,
} from '../types'
import { ConditionBar } from './ConditionBar'
import { LabelingTab } from './LabelingTab'

interface Props {
  config: ConfigResponse | null
  defaultRolloutGroup?: string
  defaultCollection?: string
  initialMode?: 'rollouts' | 'episodes'
  onRefreshConfig: () => Promise<void>
  onToast: (msg: string, isErr?: boolean) => void
  theme?: 'dark' | 'light'
}

export const UnifiedLabelingTab: React.FC<Props> = ({
  config,
  defaultRolloutGroup,
  defaultCollection,
  initialMode = 'rollouts',
  onRefreshConfig,
  onToast,
  theme = 'dark',
}) => {
  const [subTab, setSubTab] = useState<'rollouts' | 'episodes'>(initialMode)

  useEffect(() => {
    setSubTab(initialMode)
  }, [initialMode])

  const [collections, setCollections] = useState<CollectionSummary[]>([])
  const [collection, setCollection] = useState<string>('')
  const [episodesState, setEpisodesState] = useState<{ col: string; list: EpisodeListItem[] }>({ col: '', list: [] })
  const episodes = episodesState.col === collection ? episodesState.list : []
  const [epFilter, setEpFilter] = useState<'all' | 'dagger' | 'missing' | 'success' | 'failed'>('all')
  const [selectedEp, setSelectedEp] = useState<string>('')
  const [epDetail, setEpDetail] = useState<EpisodeDetailResponse | null>(null)

  const [status, setStatus] = useState<'success' | 'failed'>('success')
  const [draft, setDraft] = useState<RecordingPreset>({
    collection: '',
    boxhoehe: null,
    bauteil: null,
    position: null,
    folienlage: null,
    notes: '',
  })
  const [saving, setSaving] = useState(false)
  const [confirmDiscard, setConfirmDiscard] = useState(false)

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
    async (col: string, preserve = true) => {
      if (!col) return
      try {
        const res = await apiGet<{ ok: boolean; episodes: EpisodeListItem[] }>(
          `/api/collections/${encodeURIComponent(col)}/episodes`,
        )
        setEpisodesState({ col, list: res.episodes })
        if (!preserve || !res.episodes.some((e) => e.name === selectedEp)) {
          const firstMissing = res.episodes.find((e) => !e.complete_labels)
          setSelectedEp((firstMissing || res.episodes[0])?.name || '')
        }
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [selectedEp, onToast],
  )

  const loadEpDetail = useCallback(
    async (col: string, epName: string) => {
      if (!col || !epName) {
        setEpDetail(null)
        return
      }
      try {
        const d = await apiGet<EpisodeDetailResponse>(
          `/api/collections/${encodeURIComponent(col)}/episodes/${encodeURIComponent(epName)}`,
        )
        setEpDetail(d)
        setStatus(d.status === 'failed' ? 'failed' : 'success')
        const l = (d.labels || {}) as Record<string, unknown>
        setDraft({
          collection: col,
          boxhoehe: (l.boxhoehe as string) || null,
          bauteil: (l.bauteil as string) || null,
          position: (l.position as string) || null,
          folienlage: (l.folienlage as string) || null,
          notes: String(l.notes || ''),
        })
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [onToast],
  )

  useEffect(() => {
    if (subTab === 'episodes') {
      loadCollections()
    }
  }, [subTab, loadCollections])

  useEffect(() => {
    if (subTab === 'episodes' && collection) {
      setSelectedEp('')
      setEpDetail(null)
      loadEpisodes(collection, false)
    }
  }, [subTab, collection]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    setConfirmDiscard(false)
    if (subTab === 'episodes' && collection && selectedEp && episodesState.col === collection && episodesState.list.some((e) => e.name === selectedEp)) {
      loadEpDetail(collection, selectedEp)
    } else if (!selectedEp) {
      setEpDetail(null)
    }
  }, [subTab, collection, selectedEp, episodesState, loadEpDetail])

  const filteredEpisodes = useMemo(() => {
    return episodes.filter((ep) => {
      if (epFilter === 'dagger') return Boolean(ep.is_dagger)
      if (epFilter === 'missing') return !ep.complete_labels
      if (epFilter === 'success') return ep.status === 'success'
      if (epFilter === 'failed') return ep.status === 'failed'
      return true
    })
  }, [episodes, epFilter])

  const saveEpisode = async () => {
    if (!collection || !selectedEp) return
    setSaving(true)
    try {
      const res = await apiPost<{
        ok: boolean
        episode: string
        collection_data: { episodes: EpisodeListItem[] }
      }>(
        `/api/collections/${encodeURIComponent(collection)}/episodes/${encodeURIComponent(selectedEp)}/label`,
        {
          boxhoehe: draft.boxhoehe,
          bauteil: draft.bauteil,
          position: draft.position,
          folienlage: draft.folienlage,
          notes: draft.notes,
          status,
        },
      )
      setEpisodesState({ col: collection, list: res.collection_data.episodes })
      setSelectedEp(res.episode)
      await loadEpDetail(collection, res.episode)
      onToast(`Saved labels for ${res.episode}`)
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setSaving(false)
    }
  }

  const discardEpisode = async () => {
    if (!collection || !selectedEp) return
    setSaving(true)
    try {
      const discardedName = selectedEp
      const res = await apiPost<{
        ok: boolean
        discarded: string
        collection_data: { episodes: EpisodeListItem[] }
      }>(
        `/api/collections/${encodeURIComponent(collection)}/episodes/${encodeURIComponent(discardedName)}/discard`,
        {},
      )
      setConfirmDiscard(false)
      setEpisodesState({ col: collection, list: res.collection_data.episodes })
      const next =
        res.collection_data.episodes.find((e) => !e.complete_labels) ||
        res.collection_data.episodes[0]
      setSelectedEp(next?.name || '')
      if (!next) setEpDetail(null)
      onToast(`Discarded ${discardedName}`)
      loadCollections()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#131c31] rounded-2xl border border-[#23324d] px-4 py-3 shadow-lg">
        <div>
          <h2 className="text-sm font-extrabold text-slate-100">Unified Labeling &amp; Review</h2>
          <p className="text-xs text-slate-400">
            Eval Rollouts (with auto-filled rollout_gate setup) &amp; Recorded Episodes (Demos + HG-DAgger)
          </p>
        </div>
        <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
          {(
            [
              ['rollouts', 'Rollout Eval'],
              ['episodes', 'Demos & HG-DAgger Episodes'],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              onClick={() => setSubTab(id)}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-bold transition cursor-pointer ${
                subTab === id ? 'bg-sky-600 text-white shadow' : 'text-slate-400 hover:text-white'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {subTab === 'rollouts' ? (
        <LabelingTab config={config} defaultGroup={defaultRolloutGroup} onToast={onToast} theme={theme} />
      ) : (
        <div className="space-y-4">
          {/* Collection Bar */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 flex-wrap">
              <div>
                <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                  Collection
                </label>
                <select
                  value={collection}
                  onChange={(e) => setCollection(e.target.value)}
                  className="bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs font-bold text-slate-100 tabular-mono min-w-[260px]"
                >
                  {collections.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.total} eps{c.dagger ? `, ${c.dagger} DAgger` : ''})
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
            <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
              {(
                [
                  ['all', 'All'],
                  ['dagger', 'HG-DAgger'],
                  ['missing', 'Incomplete'],
                  ['success', 'Success'],
                  ['failed', 'Failed'],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setEpFilter(k)}
                  className={`px-2.5 py-1.5 rounded-lg text-[11px] font-bold cursor-pointer ${
                    epFilter === k ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
            {/* Episode List */}
            <div className="lg:col-span-4 bg-[#131c31] rounded-2xl border border-[#23324d] p-3 shadow-lg space-y-1.5 max-h-[640px] overflow-y-auto">
              {filteredEpisodes.map((ep) => {
                const active = ep.name === selectedEp
                return (
                  <button
                    key={ep.name}
                    type="button"
                    onClick={() => setSelectedEp(ep.name)}
                    className={`w-full text-left px-3 py-2.5 rounded-xl border transition cursor-pointer ${
                      active
                        ? 'bg-sky-950/50 border-sky-500'
                        : 'bg-[#0b1120]/70 border-slate-800/90 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-100 tabular-mono truncate">{ep.name}</span>
                      <div className="flex items-center gap-1 shrink-0">
                        {ep.is_dagger && (
                          <span className="px-1.5 py-0.5 rounded bg-purple-950 border border-purple-700 text-purple-200 text-[10px] font-bold">
                            DAgger{ep.dagger_meta?.interventions !== undefined ? `·${ep.dagger_meta.interventions}` : ''}
                          </span>
                        )}
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase ${
                            ep.status === 'success'
                              ? 'bg-emerald-950 text-emerald-300'
                              : ep.status === 'failed'
                              ? 'bg-rose-950 text-rose-300'
                              : 'bg-slate-800 text-slate-300'
                          }`}
                        >
                          {ep.status}
                        </span>
                      </div>
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1 truncate">
                      {String(ep.labels?.code || `${ep.labels?.boxhoehe || '-'} / ${ep.labels?.bauteil || '-'} / ${ep.labels?.position || '-'}`)}
                    </div>
                  </button>
                )
              })}
              {filteredEpisodes.length === 0 && (
                <div className="text-center text-xs text-slate-500 py-10">No episodes in filter.</div>
              )}
            </div>

            {/* Episode Detail */}
            <div className="lg:col-span-8 space-y-4">
              {epDetail ? (
                <>
                  <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-base font-extrabold text-white tabular-mono">
                          {epDetail.collection} / {epDetail.episode}
                        </h3>
                        <div className="text-xs text-slate-400 tabular-mono mt-0.5">
                          {epDetail.is_dagger ? 'Mode: HG-DAgger' : 'Mode: Teleop Demo'} •{' '}
                          {epDetail.has_svo2 ? `SVO2 (${epDetail.svo2_mb ?? '?'} MB)` : 'Mock/Images'} •{' '}
                          {epDetail.has_intervention_npy ? 'intervention.npy ✓' : epDetail.extracted ? 'extracted ✓' : 'raw'}
                        </div>
                      </div>
                      {epDetail.dagger_meta && (
                        <div className="px-3 py-1.5 rounded-xl bg-purple-950/60 border border-purple-700/70 text-xs text-purple-200 tabular-mono">
                          Interventions: <b>{epDetail.dagger_meta.interventions ?? 0}</b> •{' '}
                          P:{epDetail.dagger_meta.frames_by_mode?.policy ?? 0} /
                          W:{epDetail.dagger_meta.frames_by_mode?.paused ?? 0} /
                          T:{epDetail.dagger_meta.frames_by_mode?.teleop ?? 0}
                        </div>
                      )}
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="bg-[#0b1120] rounded-xl border border-slate-800 p-2">
                        <div className="text-[10px] font-bold uppercase text-slate-400 mb-1">First Front Frame</div>
                        <div className="aspect-video flex items-center justify-center overflow-hidden rounded-lg">
                          <img
                            src={`/api/collections/${encodeURIComponent(epDetail.collection)}/episodes/${encodeURIComponent(epDetail.episode)}/preview/start.jpg?t=${Date.now()}`}
                            alt="First Front Frame"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                      <div className="bg-[#0b1120] rounded-xl border border-slate-800 p-2">
                        <div className="text-[10px] font-bold uppercase text-slate-400 mb-1">Last Front Frame</div>
                        <div className="aspect-video flex items-center justify-center overflow-hidden rounded-lg">
                          <img
                            src={`/api/collections/${encodeURIComponent(epDetail.collection)}/episodes/${encodeURIComponent(epDetail.episode)}/preview/end.jpg?t=${Date.now()}`}
                            alt="Last Front Frame"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <h4 className="text-sm font-bold text-slate-100">Edit Labels &amp; Status</h4>
                      <div className="flex items-center gap-1.5">
                        {(['success', 'failed'] as const).map((s) => (
                          <button
                            key={s}
                            type="button"
                            onClick={() => setStatus(s)}
                            className={`px-3 py-1 rounded-lg text-xs font-extrabold uppercase border cursor-pointer ${
                              status === s
                                ? s === 'success'
                                  ? 'bg-emerald-600 border-emerald-400 text-white'
                                  : 'bg-rose-600 border-rose-400 text-white'
                                : 'bg-[#0b1120] border-slate-700 text-slate-300'
                            }`}
                          >
                            {s}
                          </button>
                        ))}
                      </div>
                    </div>

                    <ConditionBar
                      vocab={config?.vocabulary}
                      preset={draft}
                      onChange={(patch) => setDraft((prev) => ({ ...prev, ...patch }))}
                      onRefreshConfig={onRefreshConfig}
                      onToast={onToast}
                    />

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <div>
                        {!confirmDiscard ? (
                          <button
                            type="button"
                            disabled={saving}
                            onClick={() => setConfirmDiscard(true)}
                            className="px-3 py-2 rounded-xl text-xs font-bold bg-rose-950/70 hover:bg-rose-800/80 border border-rose-700/70 text-rose-200 cursor-pointer disabled:opacity-50"
                          >
                            Discard
                          </button>
                        ) : (
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              disabled={saving}
                              onClick={discardEpisode}
                              className="px-3 py-2 rounded-xl text-xs font-extrabold bg-rose-600 hover:bg-rose-500 text-white shadow cursor-pointer disabled:opacity-50"
                            >
                              Confirm Discard ({selectedEp})
                            </button>
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() => setConfirmDiscard(false)}
                              className="px-2.5 py-2 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                            >
                              Cancel
                            </button>
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        disabled={saving}
                        onClick={saveEpisode}
                        className="px-4 py-2 rounded-xl text-xs font-extrabold bg-sky-600 hover:bg-sky-500 text-white shadow cursor-pointer disabled:opacity-50"
                      >
                        {saving ? 'Saving...' : 'Save Episode Labels'}
                      </button>
                    </div>
                  </div>
                </>
              ) : (
                <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-10 text-center text-xs text-slate-400">
                  Select an episode on the left to inspect Front-Cam previews and edit labels.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
