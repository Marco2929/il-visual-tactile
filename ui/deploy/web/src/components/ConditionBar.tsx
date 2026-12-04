import React, { useState } from 'react'
import { apiPost } from '../api'
import { ConditionVocabulary, RecordingPreset } from '../types'

interface Props {
  vocab?: ConditionVocabulary
  preset?: RecordingPreset
  onChange: (patch: Partial<RecordingPreset>) => void | Promise<void>
  onRefreshConfig: () => Promise<void>
  onToast: (msg: string, isErr?: boolean) => void
  showCollection?: boolean
  collections?: Array<{ name: string; total?: number }>
  showNotes?: boolean
  compact?: boolean
}

export const ConditionBar: React.FC<Props> = ({
  vocab,
  preset,
  onChange,
  onRefreshConfig,
  onToast,
  showCollection = false,
  collections = [],
  showNotes = true,
  compact = false,
}) => {
  const [newPart, setNewPart] = useState('')
  const [customCol, setCustomCol] = useState('')

  const heights = vocab?.boxhoehen ?? [
    { code: 'mitte', label: 'mitte' },
    { code: 'oben', label: 'oben' },
    { code: 'unten', label: 'unten' },
  ]
  const parts = vocab?.bauteile ?? [
    { code: 'a_saeule', label: 'A-Säule' },
    { code: 'b_saeule', label: 'B-Säule' },
    { code: 'heckleuchte', label: 'Heckleuchte' },
  ]
  const positions = vocab?.positionen ?? [
    { code: 'P1', label: 'center' },
    { code: 'P2', label: 'front left' },
    { code: 'P3', label: 'front right' },
    { code: 'P4', label: 'rear left' },
    { code: 'P5', label: 'rear right' },
  ]
  const layers = vocab?.folienlagen ?? [
    { code: 'L1', label: 'top foil layer' },
    { code: 'L2', label: 'middle foil layer' },
    { code: 'L3', label: 'bottom foil layer' },
  ]

  const addPart = async () => {
    const trimmed = newPart.trim()
    if (!trimmed) return
    try {
      const res = await apiPost<{ ok: boolean; part: { code: string; label: string } }>('/api/record/parts', {
        name: trimmed,
      })
      setNewPart('')
      await onRefreshConfig()
      await onChange({ bauteil: res.part.code })
      onToast(`Added custom part: ${res.part.label}`)
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  return (
    <div className={compact ? 'space-y-2' : 'space-y-3'}>
      {showCollection && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <div>
            <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              Target Collection
            </label>
            <select
              value={preset?.collection || 'test_collection'}
              onChange={(e) => onChange({ collection: e.target.value })}
              className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs tabular-mono"
            >
              {!collections.some((c) => c.name === preset?.collection) && preset?.collection && (
                <option value={preset.collection}>{preset.collection} (new)</option>
              )}
              {collections.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} {c.total !== undefined ? `(${c.total} ep)` : ''}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
              New / Custom Collection
            </label>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={customCol}
                onChange={(e) => setCustomCol(e.target.value)}
                placeholder="e.g. folien_dagger_v1"
                className="flex-1 bg-[#0b1120] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs tabular-mono"
              />
              <button
                type="button"
                onClick={() => {
                  const clean = customCol.trim()
                  if (!clean) return
                  onChange({ collection: clean })
                  setCustomCol('')
                }}
                className="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold cursor-pointer"
              >
                Use
              </button>
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        <div>
          <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
            Box Height
          </label>
          <div className="flex flex-wrap gap-1.5">
            {heights.map((h) => (
              <button
                key={h.code}
                type="button"
                onClick={() => onChange({ boxhoehe: h.code })}
                className={`px-2.5 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                  preset?.boxhoehe === h.code
                    ? 'bg-sky-600 border-sky-400 text-white'
                    : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                }`}
              >
                {h.code}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
            Slot Position &amp; Foil Layer
          </label>
          <div className="flex flex-wrap items-center gap-1.5">
            {positions.map((p) => (
              <button
                key={p.code}
                type="button"
                title={p.label}
                onClick={() => onChange({ position: p.code })}
                className={`px-2 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                  preset?.position === p.code
                    ? 'bg-sky-600 border-sky-400 text-white'
                    : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                }`}
              >
                {p.code}
              </button>
            ))}
            <span className="text-slate-600 px-0.5">|</span>
            {layers.map((l) => (
              <button
                key={l.code}
                type="button"
                title={l.label}
                onClick={() => onChange({ folienlage: l.code })}
                className={`px-2 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                  preset?.folienlage === l.code
                    ? 'bg-indigo-600 border-indigo-400 text-white'
                    : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                }`}
              >
                {l.code}
              </button>
            ))}
            <span className="text-slate-600 px-0.5">|</span>
            {(() => {
              const isRetry = (preset?.notes ?? '').trim().toLowerCase() === 'retry'
              return (
                <>
                  <button
                    type="button"
                    title="Normaler Rollout (setzt Notes leer)"
                    onClick={() => onChange({ notes: '' })}
                    className={`px-2 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                      !isRetry
                        ? 'bg-emerald-600 border-emerald-400 text-white'
                        : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                    }`}
                  >
                    Normal
                  </button>
                  <button
                    type="button"
                    title="Retry-Rollout (setzt Notes = 'Retry')"
                    onClick={() => onChange({ notes: 'Retry' })}
                    className={`px-2 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                      isRetry
                        ? 'bg-amber-600 border-amber-400 text-white shadow-[0_0_10px_rgba(245,158,11,0.4)]'
                        : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
                    }`}
                  >
                    Retry
                  </button>
                </>
              )
            })()}
          </div>
        </div>
      </div>

      <div>
        <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
          Part (Bauteil)
        </label>
        <div className="flex flex-wrap items-center gap-1.5">
          {parts.map((bt) => (
            <button
              key={bt.code}
              type="button"
              onClick={() => onChange({ bauteil: bt.code })}
              className={`px-2.5 py-1 rounded-lg text-xs font-bold border transition cursor-pointer ${
                preset?.bauteil === bt.code
                  ? 'bg-cyan-600 border-cyan-400 text-white'
                  : 'bg-[#0b1120] border-slate-700 text-slate-300 hover:border-slate-500'
              }`}
            >
              {bt.label}
            </button>
          ))}
          <div className="inline-flex items-center gap-1 ml-1">
            <input
              type="text"
              value={newPart}
              onChange={(e) => setNewPart(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && addPart()}
              placeholder="+ Custom part"
              className="w-32 bg-[#0b1120] border border-slate-700 rounded-lg px-2 py-1 text-xs"
            />
            <button
              type="button"
              onClick={addPart}
              className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-bold border border-slate-700 cursor-pointer"
            >
              + Add
            </button>
          </div>
        </div>
      </div>

      {showNotes && (
        <div>
          <label className="block text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1">
            Condition / Notes
          </label>
          <input
            type="text"
            value={preset?.notes ?? ''}
            onChange={(e) => onChange({ notes: e.target.value })}
            placeholder="Optional notes saved to meta.json / labels.json"
            className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs"
          />
        </div>
      )}
    </div>
  )
}
