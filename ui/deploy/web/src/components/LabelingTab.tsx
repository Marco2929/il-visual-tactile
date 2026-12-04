import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { apiGet, apiPost } from '../api'
import {
  ConfigResponse,
  RolloutDetailResponse,
  RolloutGroupSummary,
  RolloutListItem,
  RolloutOutcome,
} from '../types'
import { RolloutMiniCharts } from './CanvasPlots'

interface CleanSetup {
  height: string
  part: string
  layer: string
  pos: string
  isRetry: boolean
  cleanCond: string
}

function extractCleanSetup(
  meta?: Record<string, unknown> | null,
  outcome?: Partial<RolloutOutcome> | null,
): CleanSetup {
  const m = (meta || {}) as Record<string, unknown>
  const sceneStr = String(outcome?.scene || m.scene || '').trim()
  const sceneParts = sceneStr.includes('/') ? sceneStr.split('/') : []
  const rawHeight = String(outcome?.start_height || m.start_height || '').trim().toLowerCase()
  const sceneH = (sceneParts[0] || '').trim().toLowerCase()
  const validH = (v: string) => (v === 'unten' || v === 'mitte' || v === 'oben' ? v : '')
  const height = validH(sceneH) || validH(rawHeight)
  const part = String(outcome?.part || m.part || sceneParts[1] || '').trim()
  const layer = String(outcome?.foil_layer || m.foil_layer || '').trim().toUpperCase()
  const rawPos = String(outcome?.start_position || m.start_position || '').trim().toUpperCase()
  const planCode = String(outcome?.plan_code || m.plan_code || '')
  const posMatch = planCode.match(/-(P[1-5])-/)
  const pos = /^P[1-5]$/.test(rawPos) ? rawPos : posMatch ? posMatch[1] : ''
  const rawCond = String(outcome?.conditions || m.notes || '').trim()
  const isRetry =
    rawCond.toLowerCase().includes('retry') ||
    String(outcome?.comment || '').toLowerCase().includes('retry') ||
    String(m.notes || '').toLowerCase().includes('retry')
  let cleanCond = /^(settle|hand)\s*\//i.test(rawCond) ? '' : rawCond
  if (cleanCond.toLowerCase() === 'retry') cleanCond = ''
  return { height, part, layer, pos, isRetry, cleanCond }
}

interface Props {
  config: ConfigResponse | null
  defaultGroup?: string
  onToast: (msg: string, isErr?: boolean) => void
  theme?: 'dark' | 'light'
}

const VERDICT_META: Record<string, { label: string; key: string; cls: string }> = {
  success: { label: 'Success', key: 'S', cls: 'bg-emerald-600 border-emerald-400 text-white' },
  partial: { label: 'Partial', key: 'P', cls: 'bg-amber-600 border-amber-400 text-white' },
  fail: { label: 'Fail', key: 'F', cls: 'bg-red-600 border-red-400 text-white' },
  void: { label: 'Void', key: 'V', cls: 'bg-slate-600 border-slate-400 text-white' },
}

const DOT_CLS: Record<string, string> = {
  success: 'bg-emerald-400',
  partial: 'bg-amber-400',
  fail: 'bg-red-400',
  void: 'bg-slate-500',
}

export const LabelingTab: React.FC<Props> = ({ config, defaultGroup, onToast, theme = 'dark' }) => {
  const [groups, setGroups] = useState<RolloutGroupSummary[]>([])
  const [group, setGroup] = useState<string>('')
  const [rollouts, setRollouts] = useState<RolloutListItem[]>([])
  const [stats, setStats] = useState<{
    counts: Record<string, number>
    unlabelled: number
    scored: number
    success_rate: number | null
  } | null>(null)
  const [filter, setFilter] = useState<'all' | 'unlabelled' | 'fail' | 'success'>('all')
  const [selectedName, setSelectedName] = useState<string>('')
  const [detail, setDetail] = useState<RolloutDetailResponse | null>(null)

  // Editable label state
  const [verdict, setVerdict] = useState<string>('')
  const [failureMode, setFailureMode] = useState<string>('none')
  const [behavior, setBehavior] = useState<Record<string, number | null>>({
    smoothness: null,
    accuracy: null,
    speed: null,
    recovery: null,
  })
  const [comment, setComment] = useState('')
  const [tags, setTags] = useState('')
  const [saving, setSaving] = useState(false)
  const [confirmDiscard, setConfirmDiscard] = useState(false)

  const loadGroups = useCallback(async () => {
    try {
      const res = await apiGet<{ ok: boolean; groups: RolloutGroupSummary[] }>('/api/rollouts/groups')
      setGroups(res.groups)
      if (!group && res.groups.length > 0) {
        const match = defaultGroup ? res.groups.find((g) => g.name === defaultGroup) : null
        setGroup((match || res.groups[0]).name)
      }
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }, [group, defaultGroup, onToast])

  const loadGroupRollouts = useCallback(
    async (grp: string, preserveSelection = true) => {
      if (!grp) return
      try {
        const res = await apiGet<{
          ok: boolean
          counts: Record<string, number>
          unlabelled: number
          scored: number
          success_rate: number | null
          rollouts: RolloutListItem[]
        }>(`/api/rollouts/${encodeURIComponent(grp)}`)
        setRollouts(res.rollouts)
        setStats({
          counts: res.counts,
          unlabelled: res.unlabelled,
          scored: res.scored,
          success_rate: res.success_rate,
        })
        if (!preserveSelection || !res.rollouts.some((r) => r.name === selectedName)) {
          const firstUnlabelled = res.rollouts.find((r) => r.complete && !r.outcome?.verdict)
          setSelectedName((firstUnlabelled || res.rollouts[0])?.name || '')
        }
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [selectedName, onToast],
  )

  const loadDetail = useCallback(
    async (grp: string, name: string) => {
      if (!grp || !name) {
        setDetail(null)
        return
      }
      try {
        const d = await apiGet<RolloutDetailResponse>(
          `/api/rollouts/${encodeURIComponent(grp)}/${encodeURIComponent(name)}`,
        )
        setDetail(d)
        setVerdict(d.outcome.verdict || '')
        setFailureMode(d.outcome.failure_mode || 'none')
        setBehavior({
          smoothness: d.outcome.behavior?.smoothness ?? null,
          accuracy: d.outcome.behavior?.accuracy ?? null,
          speed: d.outcome.behavior?.speed ?? null,
          recovery: d.outcome.behavior?.recovery ?? null,
        })
        setComment(d.outcome.comment || '')
        setTags((d.outcome.tags || []).join(', '))
      } catch (e) {
        onToast((e as Error).message, true)
      }
    },
    [onToast],
  )

  useEffect(() => {
    loadGroups()
  }, [loadGroups])

  useEffect(() => {
    if (group) loadGroupRollouts(group, false)
  }, [group])

  useEffect(() => {
    setConfirmDiscard(false)
    if (group && selectedName) loadDetail(group, selectedName)
    else setDetail(null)
  }, [group, selectedName, loadDetail])

  const filteredRollouts = useMemo(() => {
    return rollouts.filter((r) => {
      const v = r.outcome?.verdict
      if (filter === 'unlabelled') return r.complete && !v
      if (filter === 'fail') return v === 'fail' || v === 'partial'
      if (filter === 'success') return v === 'success'
      return true
    })
  }, [rollouts, filter])

  const handleSave = async (advanceToNextUnlabelled: boolean) => {
    if (!group || !selectedName) return
    if (!verdict) {
      onToast('Please select a verdict first (Success / Partial / Fail / Void)', true)
      return
    }
    setSaving(true)
    try {
      const res = await apiPost<{
        ok: boolean
        group_data: {
          counts: Record<string, number>
          unlabelled: number
          scored: number
          success_rate: number | null
          rollouts: RolloutListItem[]
        }
      }>(`/api/rollouts/${encodeURIComponent(group)}/${encodeURIComponent(selectedName)}/label`, {
        verdict,
        failure_mode: verdict === 'success' ? 'none' : failureMode,
        behavior,
        comment,
        tags,
      })
      setRollouts(res.group_data.rollouts)
      setStats({
        counts: res.group_data.counts,
        unlabelled: res.group_data.unlabelled,
        scored: res.group_data.scored,
        success_rate: res.group_data.success_rate,
      })
      onToast(`Saved: ${selectedName} = ${verdict} (results.jsonl / REPORT.md updated)`)
      loadGroups()

      if (advanceToNextUnlabelled) {
        const next = res.group_data.rollouts.find(
          (r) => r.complete && !r.outcome?.verdict && r.name !== selectedName,
        )
        if (next) setSelectedName(next.name)
      }
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setSaving(false)
    }
  }

  const handleDiscard = async () => {
    if (!group || !selectedName) return
    setSaving(true)
    try {
      const discardedName = selectedName
      const res = await apiPost<{
        ok: boolean
        discarded: string
        group_data: {
          counts: Record<string, number>
          unlabelled: number
          scored: number
          success_rate: number | null
          rollouts: RolloutListItem[]
        }
      }>(`/api/rollouts/${encodeURIComponent(group)}/${encodeURIComponent(discardedName)}/discard`, {})
      setConfirmDiscard(false)
      setRollouts(res.group_data.rollouts)
      setStats({
        counts: res.group_data.counts,
        unlabelled: res.group_data.unlabelled,
        scored: res.group_data.scored,
        success_rate: res.group_data.success_rate,
      })
      const next =
        res.group_data.rollouts.find((r) => r.complete && !r.outcome?.verdict) ||
        res.group_data.rollouts[0]
      setSelectedName(next?.name || '')
      if (!next) setDetail(null)
      onToast(`Discarded ${discardedName}`)
      loadGroups()
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setSaving(false)
    }
  }

  // Keyboard shortcuts S/P/F/V + Ctrl+Enter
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
      if (k === 's') {
        setVerdict('success')
        setFailureMode('none')
      } else if (k === 'p') setVerdict('partial')
      else if (k === 'f') setVerdict('fail')
      else if (k === 'v') setVerdict('void')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const failureModes = config?.failure_modes ?? [
    'none',
    'approach_height',
    'approach_xy',
    'grasp_miss',
    'grasp_slip',
    'premature_lift',
    'no_lift',
    'stalled',
    'oscillation',
    'collision',
    'joint_limit',
    'buffer_starved',
    'operator_abort',
    'other',
  ]
  const behKeys = config?.behavior_keys ?? ['smoothness', 'accuracy', 'speed', 'recovery']

  return (
    <div className="space-y-4">
      {/* Group Selector + KPI Header */}
      <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 flex-wrap">
          <div>
            <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Rollout Group (data/rollouts/runs)
            </label>
            <select
              value={group}
              onChange={(e) => setGroup(e.target.value)}
              className="bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs font-bold text-slate-100 tabular-mono min-w-[260px]"
            >
              {groups.map((g) => (
                <option key={g.name} value={g.name}>
                  {g.name} ({g.complete} runs, {g.unlabelled} unlabelled)
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            onClick={() => {
              loadGroups()
              if (group) loadGroupRollouts(group, true)
            }}
            className="mt-4 px-3 py-2 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 border border-slate-700 cursor-pointer"
          >
            Refresh
          </button>
        </div>

        {stats && (
          <div className="flex flex-wrap items-center gap-3 tabular-mono">
            <div className="px-3.5 py-2 rounded-xl bg-[#0b1120] border border-slate-800">
              <div className="text-[10px] text-slate-400 uppercase">Success Rate</div>
              <div className="text-lg font-extrabold text-emerald-400">
                {stats.success_rate !== null ? `${stats.success_rate.toFixed(1)}%` : '--'}
              </div>
            </div>
            <div className="px-3 py-2 rounded-xl bg-[#0b1120] border border-slate-800 text-xs space-x-3">
              <span className="text-emerald-400 font-bold">S: {stats.counts.success ?? 0}</span>
              <span className="text-amber-400 font-bold">P: {stats.counts.partial ?? 0}</span>
              <span className="text-red-400 font-bold">F: {stats.counts.fail ?? 0}</span>
              <span className="text-slate-400">V: {stats.counts.void ?? 0}</span>
              <span className="text-sky-400 font-bold">Open: {stats.unlabelled}</span>
            </div>
          </div>
        )}
      </div>

      {/* Main Split: Left List (4 cols) + Right Inspector & Label Form (8 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-4 bg-[#131c31] rounded-2xl border border-[#23324d] p-3 shadow-lg space-y-3">
          <div className="flex items-center gap-1 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
            {(
              [
                ['all', 'All'],
                ['unlabelled', `Open (${stats?.unlabelled ?? 0})`],
                ['fail', 'Fail/Part'],
                ['success', 'Success'],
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

          <div className="space-y-1.5 max-h-[600px] overflow-y-auto pr-1">
            {filteredRollouts.map((r) => {
              const v = r.outcome?.verdict
              const active = r.name === selectedName
              const dur = r.summary?.duration_s ? `${Number(r.summary.duration_s).toFixed(1)}s` : '-'
              return (
                <button
                  key={r.name}
                  type="button"
                  onClick={() => setSelectedName(r.name)}
                  className={`w-full text-left px-3 py-2.5 rounded-xl border transition cursor-pointer ${
                    active
                      ? 'bg-sky-950/50 border-sky-500'
                      : 'bg-[#0b1120]/70 border-slate-800/90 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2 text-xs font-bold tabular-mono text-slate-100">
                      <span className={`w-2.5 h-2.5 rounded-full ${v ? DOT_CLS[v] : 'bg-sky-400 animate-pulse'}`} />
                      {r.name}
                    </span>
                    <span className="text-[11px] text-slate-400 tabular-mono">
                      {dur} • {v ? v.toUpperCase() : r.complete ? 'UNLABELLED' : 'REC/INCOMPLETE'}
                    </span>
                  </div>
                  {(() => {
                    const s = extractCleanSetup(r.meta, r.outcome)
                    const fm = r.outcome?.failure_mode && r.outcome.failure_mode !== 'none' ? `[${r.outcome.failure_mode}]` : ''
                    const noteTxt = r.outcome?.comment || s.cleanCond
                    return (
                      <div className="flex flex-wrap items-center gap-1 text-[11px] text-slate-400 mt-1">
                        {s.height && (
                          <span className="px-1.5 py-0 rounded bg-indigo-950/80 border border-indigo-700/60 text-indigo-200 font-semibold">
                            {s.height}
                          </span>
                        )}
                        {s.part && (
                          <span className="px-1.5 py-0 rounded bg-cyan-950/70 border border-cyan-700/50 text-cyan-200 font-semibold">
                            {s.part}
                          </span>
                        )}
                        {s.layer && (
                          <span className="px-1.5 py-0 rounded bg-sky-950/80 border border-sky-700/60 text-sky-300 font-bold">
                            {s.layer}
                          </span>
                        )}
                        {s.pos && (
                          <span className="px-1.5 py-0 rounded bg-slate-800 border border-slate-700 text-slate-200 font-bold tabular-mono">
                            {s.pos}
                          </span>
                        )}
                        {s.isRetry && (
                          <span className="px-1.5 py-0 rounded bg-amber-950/80 border border-amber-600/60 text-amber-300 font-bold">
                            Retry
                          </span>
                        )}
                        {fm && <span className="text-rose-300 font-mono">{fm}</span>}
                        {noteTxt && <span className="truncate text-slate-400">{noteTxt}</span>}
                      </div>
                    )
                  })()}
                </button>
              )
            })}
            {filteredRollouts.length === 0 && (
              <div className="text-center text-xs text-slate-500 py-8">No matching rollouts.</div>
            )}
          </div>
        </div>

        {/* Right Detail & Form */}
        <div className="lg:col-span-8 space-y-4">
          {detail ? (
            <>
              <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-base font-extrabold text-white tabular-mono">
                      {detail.group} / {detail.rollout}
                    </h3>
                    <div className="text-xs text-slate-400 tabular-mono mt-0.5">
                      Duration: {String(detail.summary?.duration_s ?? '-')}s • Chunks:{' '}
                      {String((detail.summary?.counts as Record<string, unknown>)?.chunks ?? '-')} • Stop:{' '}
                      {String(detail.summary?.stop_reason ?? '-')} •{' '}
                      {detail.has_wrist_bag ? 'wrist_bag ✓' : 'no wrist_bag'}
                    </div>
                  </div>
                  <div className="flex items-center gap-3 text-[11px] font-semibold">
                    <span className="inline-flex items-center gap-1.5 text-sky-400">
                      <span className="w-3 h-0.5 bg-sky-400" />
                      Progress
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-emerald-400">
                      <span className="w-3 h-0.5 bg-emerald-400" />
                      Target Z
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-amber-400">
                      <span className="w-3 h-0.5 bg-amber-400" />
                      Hand Closure
                    </span>
                  </div>
                </div>
                <RolloutMiniCharts detail={detail} theme={theme} />
                {(() => {
                  const s = extractCleanSetup(detail.meta, detail.outcome)
                  if (!s.height && !s.part && !s.layer && !s.pos && !s.cleanCond && !s.isRetry) return null
                  return (
                    <div className="text-xs text-slate-300 bg-[#0b1120] px-3 py-2 rounded-lg border border-slate-800 flex flex-wrap items-center gap-2">
                      <span className="text-slate-500 font-semibold">Setup:</span>
                      {s.height && (
                        <span className="px-2 py-0.5 rounded bg-indigo-950/70 border border-indigo-700/60 text-indigo-200 font-bold">
                          {s.height}
                        </span>
                      )}
                      {s.part && (
                        <span className="px-2 py-0.5 rounded bg-cyan-950/70 border border-cyan-700/60 text-cyan-300 font-bold">
                          {s.part}
                        </span>
                      )}
                      {s.layer && (
                        <span className="px-2 py-0.5 rounded bg-sky-950/70 border border-sky-700/60 text-sky-300 font-bold">
                          {s.layer}
                        </span>
                      )}
                      {s.pos && (
                        <span className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-200 font-bold tabular-mono">
                          {s.pos}
                        </span>
                      )}
                      <span
                        className={`px-2 py-0.5 rounded border font-bold ${
                          s.isRetry
                            ? 'bg-amber-950/70 border-amber-600/60 text-amber-300'
                            : 'bg-emerald-950/60 border-emerald-700/50 text-emerald-300'
                        }`}
                      >
                        {s.isRetry ? 'Retry' : 'Normal'}
                      </span>
                      {s.cleanCond && <span className="text-slate-300">{s.cleanCond}</span>}
                    </div>
                  )
                })()}
              </div>

              {/* Annotation Form matching annotate_rollouts.py */}
              <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-4">
                <div>
                  <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                    Verdict (Keys S / P / F / V)
                  </label>
                  <div className="grid grid-cols-4 gap-2">
                    {Object.entries(VERDICT_META).map(([v, m]) => (
                      <button
                        key={v}
                        type="button"
                        onClick={() => {
                          setVerdict(v)
                          if (v === 'success') setFailureMode('none')
                        }}
                        className={`py-2.5 px-3 rounded-xl border text-xs font-extrabold transition cursor-pointer ${
                          verdict === v
                            ? m.cls
                            : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        [{m.key}] {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                {verdict !== 'success' && (
                  <div>
                    <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                      Failure Mode
                    </label>
                    <div className="flex flex-wrap gap-1.5">
                      {failureModes.map((fm) => (
                        <button
                          key={fm}
                          type="button"
                          onClick={() => setFailureMode(fm)}
                          className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition cursor-pointer ${
                            failureMode === fm
                              ? 'bg-rose-600 border-rose-400 text-white'
                              : 'bg-[#0b1120] border-slate-800 text-slate-300 hover:border-slate-600'
                          }`}
                        >
                          {fm}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <div>
                  <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                    Behaviour Scores (0 = Bad · 1 = OK · 2 = Clean)
                  </label>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {behKeys.map((k) => (
                      <div key={k} className="bg-[#0b1120] p-2 rounded-xl border border-slate-800">
                        <div className="text-[11px] font-semibold text-slate-400 capitalize mb-1.5">{k}</div>
                        <div className="flex gap-1">
                          {[0, 1, 2].map((val) => (
                            <button
                              key={val}
                              type="button"
                              onClick={() =>
                                setBehavior((prev) => ({
                                  ...prev,
                                  [k]: prev[k] === val ? null : val,
                                }))
                              }
                              className={`flex-1 py-1 rounded text-xs font-bold cursor-pointer ${
                                behavior[k] === val
                                  ? 'bg-sky-600 text-white'
                                  : 'bg-slate-800 text-slate-400 hover:text-white'
                              }`}
                            >
                              {val}
                            </button>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="sm:col-span-2">
                    <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                      Comment
                    </label>
                    <textarea
                      rows={2}
                      value={comment}
                      onChange={(e) => setComment(e.target.value)}
                      placeholder="What did the policy actually do?"
                      className="w-full bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-1">
                      Tags (comma-separated)
                    </label>
                    <input
                      type="text"
                      value={tags}
                      onChange={(e) => setTags(e.target.value)}
                      placeholder="slip, height, retry"
                      className="w-full bg-[#0b1120] border border-slate-700 rounded-xl px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex items-center gap-2 flex-wrap">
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
                          onClick={handleDiscard}
                          className="px-3 py-2 rounded-xl text-xs font-extrabold bg-rose-600 hover:bg-rose-500 text-white shadow cursor-pointer disabled:opacity-50"
                        >
                          Confirm Discard ({selectedName})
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
                    <div className="text-[11px] text-slate-500 tabular-mono">
                      {detail.outcome.annotated_wall
                        ? `Last labelled: ${detail.outcome.annotated_wall.slice(0, 19)}`
                        : 'Not labelled yet'}
                    </div>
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
                      Save & Next Open (Ctrl+Enter)
                    </button>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-8 text-center text-sm text-slate-400">
              Select a rollout on the left.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
