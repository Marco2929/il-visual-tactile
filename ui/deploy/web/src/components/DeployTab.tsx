import React, { useMemo, useState } from 'react'
import { apiPost } from '../api'
import {
  AppStateResponse,
  ConfigResponse,
  CuratedCheckpoint,
  DeployFormState,
} from '../types'

interface Props {
  config: ConfigResponse | null
  appState: AppStateResponse | null
  form: DeployFormState
  onUpdateForm: (patch: Partial<DeployFormState>) => void
  onRefreshConfig: () => Promise<void>
  policyLogs: Array<{ id: number; t: number; line: string }>
  loggerLogs: Array<{ id: number; t: number; line: string }>
  onGoLive: () => void
  onOpenEval?: (runDir: string) => void
  onToast: (msg: string, isErr?: boolean) => void
}

const NOTE_CHIPS = [
  'Pallet nominal height',
  'Foil bottom',
  'Foil middle',
  'Foil top',
  'Progress shadow mode',
]

export const DeployTab: React.FC<Props> = ({
  config,
  appState,
  form,
  onUpdateForm,
  onRefreshConfig,
  policyLogs,
  loggerLogs,
  onGoLive,
  onOpenEval,
  onToast,
}) => {
  const [busy, setBusy] = useState(false)
  const [pinName, setPinName] = useState('')
  const [pinDesc, setPinDesc] = useState('')
  const [showPin, setShowPin] = useState(false)

  const curated = config?.catalog?.curated ?? []
  const runs = config?.catalog?.runs ?? []
  const progressHeads = config?.catalog?.progress_heads ?? []

  const selectedRun = useMemo(
    () => runs.find((r) => r.run_dir === form.runDir) ?? runs[0],
    [runs, form.runDir],
  )

  const applyCurated = (c: CuratedCheckpoint) => {
    const ph = progressHeads.find((p) => p.name === c.progress_head)?.path ?? form.progressCheckpoint
    onUpdateForm({
      mode: c.mode,
      runDir: c.run_dir,
      ckptFile: c.ckpt_file,
      inferenceSteps: c.inference_steps,
      useProgress: c.use_progress,
      progressCheckpoint: ph,
      loggerLabel: c.default_label,
    })
    onToast(`Preset loaded: ${c.name}`)
  }

  const handleSelectRun = (runDir: string) => {
    const r = runs.find((x) => x.run_dir === runDir)
    if (!r) return
    const bestCkpt = r.checkpoints[0]?.stem ?? ''
    onUpdateForm({
      mode: r.suggested_mode,
      runDir: r.run_dir,
      ckptFile: bestCkpt,
      loggerLabel: `${r.task_name}_${bestCkpt.slice(0, 10)}`.replace(/[^a-zA-Z0-9_=.-]+/g, '_'),
    })
  }

  const startPolicy = async () => {
    setBusy(true)
    try {
      await apiPost('/api/policy/start', {
        mode: form.mode,
        run_dir: form.runDir,
        ckpt_file: form.ckptFile,
        inference_steps: form.inferenceSteps,
        use_progress: form.useProgress,
        progress_checkpoint: form.progressCheckpoint,
        progress_threshold: form.progressThreshold,
        ema_alpha: form.emaAlpha,
        enable_stop: form.enableStop,
        episode: form.mockEpisode,
        store: form.mockStore,
        hz: form.mockHz,
        loop: form.mockLoop,
      })
      onToast(`${form.mode} started`)
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const stopPolicy = async () => {
    setBusy(true)
    try {
      await apiPost('/api/policy/stop')
      onToast('Policy stopped')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const startLogger = async () => {
    setBusy(true)
    try {
      await apiPost('/api/logger/start', {
        ckpt: form.ckptFile || 'mock',
        label: form.loggerLabel || form.ckptFile || 'rollout',
        run_dir: form.runDir,
        inference_steps: form.inferenceSteps,
        notes: form.loggerNotes,
        bag_wrist: form.loggerBagWrist,
        log_pc: form.loggerLogPc,
      })
      onToast(`Rollout logger started → ${form.loggerLabel}`)
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const stopLogger = async () => {
    setBusy(true)
    try {
      await apiPost('/api/logger/stop')
      onToast('Rollout logger stopped')
    } catch (e) {
      onToast((e as Error).message, true)
    } finally {
      setBusy(false)
    }
  }

  const startBoth = async () => {
    await startLogger()
    await startPolicy()
    onGoLive()
  }

  const handlePinYaml = async () => {
    if (form.mode === 'mock') return
    try {
      await apiPost('/api/checkpoints/save', {
        name: pinName || `${selectedRun?.run_name || 'Run'} (${form.ckptFile.slice(0, 12)})`,
        description: pinDesc || `Task: ${selectedRun?.task_name || '-'}`,
        mode: form.mode,
        run_dir: form.runDir,
        ckpt_file: form.ckptFile,
        default_label: form.loggerLabel,
        inference_steps: form.inferenceSteps,
        use_progress: form.useProgress,
        progress_head: progressHeads.find((p) => p.path === form.progressCheckpoint)?.name || 'prg_0008_mt_sqrt_inv',
      })
      await onRefreshConfig()
      setShowPin(false)
      setPinName('')
      setPinDesc('')
      onToast('Checkpoint saved to ui/deploy/checkpoints.yaml')
    } catch (e) {
      onToast((e as Error).message, true)
    }
  }

  const policyRunning = Boolean(appState?.processes?.policy?.running)
  const loggerRunning = Boolean(appState?.processes?.logger?.running)

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* Left: YAML Presets & Checkpoint Browser */}
        <div className="lg:col-span-6 space-y-4">
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="text-sm font-bold text-slate-100">Curated Checkpoints (checkpoints.yaml)</h3>
                <p className="text-xs text-slate-400">1-click preset incl. description, script mode & logger label</p>
              </div>
              <button
                type="button"
                onClick={onRefreshConfig}
                className="px-2.5 py-1 text-xs font-semibold rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
              >
                Reload YAML
              </button>
            </div>
            <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
              {curated.map((c) => {
                const active = form.runDir === c.run_dir && form.ckptFile === c.ckpt_file && form.mode === c.mode
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => applyCurated(c)}
                    className={`w-full text-left p-3 rounded-xl border transition cursor-pointer ${
                      active
                        ? 'bg-sky-950/50 border-sky-500 shadow-[0_0_0_1px_rgba(56,189,248,0.4)]'
                        : 'bg-[#0b1120]/80 border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-100">{c.name}</span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                            c.mode === 'deploy_relative'
                              ? 'bg-indigo-950 text-indigo-300 border border-indigo-700'
                              : 'bg-cyan-950 text-cyan-300 border border-cyan-700'
                          }`}
                        >
                          {c.mode === 'deploy_relative' ? 'RELATIVE' : 'ABSOLUTE'}
                        </span>
                        {!c.exists && (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-red-950 text-red-300">
                            MISSING
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">{c.description}</div>
                    <div className="text-[10px] text-slate-500 tabular-mono mt-1 truncate">
                      {c.ckpt_file} • label: {c.default_label}
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* All Discovered Runs Browser */}
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-100">
                All Trained Models ({runs.length} runs in data/training/models)
              </h3>
              {form.mode !== 'mock' && (
                <button
                  type="button"
                  onClick={() => setShowPin(!showPin)}
                  className="text-xs font-semibold text-sky-400 hover:text-sky-300 cursor-pointer"
                >
                  + Pin to checkpoints.yaml
                </button>
              )}
            </div>

            {showPin && (
              <div className="p-3 rounded-xl bg-[#0b1120] border border-sky-700/60 space-y-2">
                <input
                  type="text"
                  value={pinName}
                  onChange={(e) => setPinName(e.target.value)}
                  placeholder="Display name (e.g. Ablation Relative Ep 70)"
                  className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
                />
                <input
                  type="text"
                  value={pinDesc}
                  onChange={(e) => setPinDesc(e.target.value)}
                  placeholder="Short description (camera, notes...)"
                  className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
                />
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setShowPin(false)}
                    className="px-2.5 py-1 text-xs rounded-lg bg-slate-800 text-slate-300 cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={handlePinYaml}
                    className="px-3 py-1 text-xs font-bold rounded-lg bg-sky-600 text-white cursor-pointer"
                  >
                    Save to YAML
                  </button>
                </div>
              </div>
            )}

            <div className="space-y-2">
              <div>
                <label className="block text-[11px] font-semibold text-slate-400 mb-1">Training Run</label>
                <select
                  value={form.runDir}
                  onChange={(e) => handleSelectRun(e.target.value)}
                  className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 tabular-mono"
                >
                  {runs.map((r) => (
                    <option key={r.run_dir} value={r.run_dir}>
                      [{r.group}] {r.display_name || r.run_name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-semibold text-slate-400 mb-1">Checkpoint (.ckpt)</label>
                <select
                  value={form.ckptFile}
                  onChange={(e) => onUpdateForm({ ckptFile: e.target.value })}
                  className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 tabular-mono"
                >
                  {(selectedRun?.checkpoints ?? []).map((ck) => (
                    <option key={ck.stem} value={ck.stem}>
                      {ck.stem}
                      {ck.metric !== null ? `  (mse=${ck.metric.toFixed(4)})` : ''}
                    </option>
                  ))}
                </select>
              </div>

              {/* Pre-Rollout Offline Eval Gate Badge */}
              {selectedRun && form.mode !== 'mock' && (
                <div
                  className={`rounded-xl border p-3 space-y-1.5 ${
                    selectedRun.eval?.gate?.status === 'PASS'
                      ? 'bg-emerald-950/30 border-emerald-600/50'
                      : selectedRun.eval?.gate?.status === 'WARN'
                      ? 'bg-amber-950/30 border-amber-500/60'
                      : selectedRun.eval?.gate?.status === 'FAIL'
                      ? 'bg-red-950/35 border-red-500/70'
                      : 'bg-[#0b1120] border-slate-800'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-bold text-slate-300">Offline Pre-Rollout Gate</span>
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-extrabold border ${
                          selectedRun.eval?.gate?.status === 'PASS'
                            ? 'bg-emerald-950/80 border-emerald-500/70 text-emerald-300'
                            : selectedRun.eval?.gate?.status === 'WARN'
                            ? 'bg-amber-950/80 border-amber-500/70 text-amber-300'
                            : selectedRun.eval?.gate?.status === 'FAIL'
                            ? 'bg-red-950/80 border-red-500/70 text-red-300'
                            : 'bg-slate-800 border-slate-700 text-slate-400'
                        }`}
                      >
                        {selectedRun.eval?.gate?.status ?? 'NO EVAL'}
                      </span>
                    </div>
                    {onOpenEval && (
                      <button
                        type="button"
                        onClick={() => onOpenEval(selectedRun.run_dir)}
                        className="text-[11px] font-bold text-sky-400 hover:text-sky-300 cursor-pointer"
                      >
                        Details & Plots →
                      </button>
                    )}
                  </div>
                  {selectedRun.eval?.gate ? (
                    <>
                      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[11px] text-slate-300 tabular-mono">
                        <span>
                          Pos:{' '}
                          {selectedRun.eval.best_pos_mae_mm !== null && selectedRun.eval.best_pos_mae_mm !== undefined
                            ? `${selectedRun.eval.best_pos_mae_mm.toFixed(1)}mm`
                            : '–'}
                        </span>
                        <span>
                          Z_err:{' '}
                          {selectedRun.eval.dryrun_closed?.z_min_err_p50_mm !== null &&
                          selectedRun.eval.dryrun_closed?.z_min_err_p50_mm !== undefined
                            ? `${selectedRun.eval.dryrun_closed.z_min_err_p50_mm > 0 ? '+' : ''}${selectedRun.eval.dryrun_closed.z_min_err_p50_mm.toFixed(1)}mm`
                            : '–'}
                        </span>
                        <span>
                          Pullback:{' '}
                          {selectedRun.eval.dryrun_closed?.seam_pullback_p50_mm !== null &&
                          selectedRun.eval.dryrun_closed?.seam_pullback_p50_mm !== undefined
                            ? `${selectedRun.eval.dryrun_closed.seam_pullback_p50_mm.toFixed(1)}mm`
                            : '–'}
                        </span>
                        <span>
                          Lat:{' '}
                          {selectedRun.eval.latency?.infer_p50_ms !== null &&
                          selectedRun.eval.latency?.infer_p50_ms !== undefined
                            ? `${selectedRun.eval.latency.infer_p50_ms.toFixed(0)}ms`
                            : '–'}
                        </span>
                      </div>
                      {selectedRun.eval.gate.reasons?.length > 0 && (
                        <div className="text-[11px] text-amber-200/90 truncate" title={selectedRun.eval.gate.reasons.join(' | ')}>
                          ⚠ {selectedRun.eval.gate.reasons[0]}
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="text-[11px] text-slate-400">
                      No offline evaluation yet for this model — click "Details & Plots →" to run `eval_run.py`.
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right: Mode, Progress Head, Logger & Launch Controls */}
        <div className="lg:col-span-6 space-y-4">
          <div className="bg-[#131c31] rounded-2xl border border-[#23324d] p-4 shadow-lg space-y-4">
            <div>
              <label className="block text-[11px] font-bold uppercase tracking-wider text-slate-400 mb-2">
                Deployment Mode
              </label>
              <div className="grid grid-cols-3 gap-2 bg-[#0b1120] p-1 rounded-xl border border-slate-800">
                {(
                  [
                    ['deploy_relative', 'deploy_relative.py'],
                    ['deploy', 'deploy.py (Abs)'],
                    ['mock', 'Mock Replay'],
                  ] as const
                ).map(([m, label]) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onUpdateForm({ mode: m })}
                    className={`py-2 px-3 rounded-lg text-xs font-bold transition cursor-pointer ${
                      form.mode === m ? 'bg-sky-600 text-white shadow' : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {form.mode === 'mock' ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-[#0b1120] p-3 rounded-xl border border-slate-800">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Episode</label>
                  <input
                    type="number"
                    value={form.mockEpisode}
                    onChange={(e) => onUpdateForm({ mockEpisode: Number(e.target.value) })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs tabular-mono"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Store</label>
                  <select
                    value={form.mockStore}
                    onChange={(e) => onUpdateForm({ mockStore: e.target.value as 'demos' | 'rollouts' })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs"
                  >
                    <option value="demos">demos (ep 275)</option>
                    <option value="rollouts">rollouts</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Rate (Hz)</label>
                  <input
                    type="number"
                    value={form.mockHz}
                    onChange={(e) => onUpdateForm({ mockHz: Number(e.target.value) })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs tabular-mono"
                  />
                </div>
                <div className="flex items-end pb-1">
                  <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.mockLoop}
                      onChange={(e) => onUpdateForm({ mockLoop: e.target.checked })}
                      className="accent-sky-500"
                    />
                    Loop
                  </label>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 bg-[#0b1120] p-3 rounded-xl border border-slate-800">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Inference Steps</label>
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={form.inferenceSteps}
                    onChange={(e) => onUpdateForm({ inferenceSteps: Number(e.target.value) })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs tabular-mono"
                  />
                </div>
                <div className="flex items-end pb-1.5">
                  <label className="flex items-center gap-2 text-xs font-semibold text-slate-200 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.useProgress}
                      onChange={(e) => onUpdateForm({ useProgress: e.target.checked })}
                      className="accent-sky-500"
                    />
                    Enable --use-progress
                  </label>
                </div>
              </div>
            )}

            {/* Progress Head */}
            <div className="bg-[#0b1120] p-3 rounded-xl border border-slate-800 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-200">Progress Head & Gate</span>
                <label className="flex items-center gap-1.5 text-xs text-amber-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={form.enableStop}
                    onChange={(e) => onUpdateForm({ enableStop: e.target.checked })}
                    className="accent-amber-500"
                  />
                  --enable-stop (Default OFF = Shadow Mode)
                </label>
              </div>
              <select
                value={form.progressCheckpoint}
                onChange={(e) => onUpdateForm({ progressCheckpoint: e.target.value })}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs tabular-mono"
              >
                {progressHeads.map((ph) => (
                  <option key={ph.path} value={ph.path}>
                    {ph.name}
                    {ph.is_recommended ? ' ★ recommended' : ''}
                  </option>
                ))}
              </select>
            </div>

            {/* Logger Settings (log_rollout.py) */}
            <div className="bg-[#0b1120] p-3 rounded-xl border border-slate-800 space-y-2.5">
              <div className="text-xs font-bold text-slate-200">Rollout Debug Logger (log_rollout.py)</div>
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Group Folder (--label)</label>
                  <input
                    type="text"
                    value={form.loggerLabel}
                    onChange={(e) => onUpdateForm({ loggerLabel: e.target.value })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs tabular-mono"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Condition (--notes)</label>
                  <input
                    type="text"
                    value={form.loggerNotes}
                    onChange={(e) => onUpdateForm({ loggerNotes: e.target.value })}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {NOTE_CHIPS.map((ch) => (
                  <button
                    key={ch}
                    type="button"
                    onClick={() => onUpdateForm({ loggerNotes: ch })}
                    className="px-2 py-0.5 text-[11px] rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
                  >
                    {ch}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-4 pt-1 text-xs text-slate-300">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={form.loggerBagWrist}
                    onChange={(e) => onUpdateForm({ loggerBagWrist: e.target.checked })}
                    className="accent-sky-500"
                  />
                  Record Wrist Bag
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={form.loggerLogPc}
                    onChange={(e) => onUpdateForm({ loggerLogPc: e.target.checked })}
                    className="accent-sky-500"
                  />
                  Log PointCloud
                </label>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 pt-1">
              <button
                type="button"
                disabled={busy}
                onClick={startBoth}
                className="sm:col-span-3 py-2.5 px-4 rounded-xl text-xs font-extrabold bg-emerald-600 hover:bg-emerald-500 text-white shadow cursor-pointer disabled:opacity-50"
              >
                Start Both (Logger + {form.mode}) → Live Monitor
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={policyRunning ? stopPolicy : startPolicy}
                className={`py-2 px-3 rounded-xl text-xs font-bold cursor-pointer ${
                  policyRunning ? 'bg-red-700 hover:bg-red-600 text-white' : 'bg-sky-600 hover:bg-sky-500 text-white'
                }`}
              >
                {policyRunning ? 'Stop Policy' : 'Start Policy'}
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={loggerRunning ? stopLogger : startLogger}
                className={`py-2 px-3 rounded-xl text-xs font-bold cursor-pointer ${
                  loggerRunning ? 'bg-red-700 hover:bg-red-600 text-white' : 'bg-indigo-600 hover:bg-indigo-500 text-white'
                }`}
              >
                {loggerRunning ? 'Stop Logger' : 'Start Logger'}
              </button>
              <button
                type="button"
                onClick={onGoLive}
                className="py-2 px-3 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 cursor-pointer"
              >
                Go to Live Monitor →
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Live Split Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-[#131c31] rounded-2xl border border-[#23324d] overflow-hidden">
          <div className="px-4 py-2 border-b border-slate-800 flex justify-between items-center text-xs font-bold">
            <span>Policy Terminal Output</span>
            <span className={policyRunning ? 'text-emerald-400' : 'text-slate-500'}>
              {policyRunning ? '● RUNNING' : 'IDLE'}
            </span>
          </div>
          <pre className="p-3 bg-[#090e1a] text-[11px] text-slate-300 tabular-mono h-48 overflow-y-auto whitespace-pre-wrap">
            {policyLogs.slice(-100).map((l) => l.line).join('\n') || 'No output yet...'}
          </pre>
        </div>
        <div className="bg-[#131c31] rounded-2xl border border-[#23324d] overflow-hidden">
          <div className="px-4 py-2 border-b border-slate-800 flex justify-between items-center text-xs font-bold">
            <span>Rollout Logger Output (log_rollout.py)</span>
            <span className={loggerRunning ? 'text-emerald-400' : 'text-slate-500'}>
              {loggerRunning ? '● ARMED / REC' : 'IDLE'}
            </span>
          </div>
          <pre className="p-3 bg-[#090e1a] text-[11px] text-slate-300 tabular-mono h-48 overflow-y-auto whitespace-pre-wrap">
            {loggerLogs.slice(-100).map((l) => l.line).join('\n') || 'No output yet...'}
          </pre>
        </div>
      </div>
    </div>
  )
}
