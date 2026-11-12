import React, { useEffect, useRef } from 'react'
import { EePoseSample, ProgressSample, RolloutDetailResponse } from '../types'

const ACCENTS: Record<number, string> = {
  0: '#3b82f6',
  1: '#f59e0b',
  2: '#22c55e',
  3: '#ef4444',
}

const SHORT_NAMES = ['0 APPR', '1 PINCH', '2 LIFT', '3 MISS']

type ThemeMode = 'dark' | 'light'

function palette(theme: ThemeMode) {
  const light = theme === 'light'
  return {
    bg: light ? '#f8fafc' : '#0b1120',
    grid: light ? '#e2e8f0' : '#1a253b',
    gridZero: light ? '#cbd5e1' : '#27354f',
    tick: light ? '#475569' : '#64748b',
    empty: light ? '#64748b' : '#475569',
    fallback: light ? '#334155' : '#e2e8f0',
    progStroke: light ? '#0284c7' : '#38bdf8',
    progFill0: light ? 'rgba(2, 132, 199, 0.22)' : 'rgba(56, 189, 248, 0.30)',
    progFill1: light ? 'rgba(2, 132, 199, 0.02)' : 'rgba(56, 189, 248, 0.02)',
    gateStroke: light ? '#e11d48' : '#fb7185',
    eeX: light ? '#2563eb' : '#60a5fa',
    eeY: light ? '#7c3aed' : '#a78bfa',
    eeTgtZ: light ? '#d97706' : '#fbbf24',
    eeZ: light ? '#059669' : '#34d399',
    closure: light ? '#d97706' : '#f59e0b',
    borderCls: light ? 'border-slate-200' : 'border-slate-800/90',
  }
}

function setupCanvas(
  canvas: HTMLCanvasElement,
  logicalH: number,
  theme: ThemeMode = 'dark',
): { ctx: CanvasRenderingContext2D; W: number; H: number } {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const rect = canvas.getBoundingClientRect()
  const W = Math.max(320, Math.round(rect.width || 720))
  const H = logicalH
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr)
    canvas.height = Math.round(H * dpr)
  }
  const ctx = canvas.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, W, H)
  ctx.fillStyle = palette(theme).bg
  ctx.fillRect(0, 0, W, H)
  return { ctx, W, H }
}

function drawPhaseBands(
  ctx: CanvasRenderingContext2D,
  history: ProgressSample[],
  padL: number,
  pw: number,
  padT: number,
  ph: number,
) {
  const n = history.length
  if (n < 2) return
  let spanStart = 0
  for (let i = 1; i <= n; i++) {
    const prevSid = history[spanStart].state_id
    const curSid = i < n ? history[i].state_id : null
    if (i === n || curSid !== prevSid) {
      if (prevSid !== null && prevSid !== undefined && ACCENTS[prevSid]) {
        const x0 = padL + (spanStart / (n - 1)) * pw
        const x1 = padL + (Math.min(i, n - 1) / (n - 1)) * pw
        ctx.fillStyle = ACCENTS[prevSid] + '1f'
        ctx.fillRect(x0, padT - 4, Math.max(2, x1 - x0), ph + 8)
      }
      spanStart = i
    }
  }
}

function drawGlowDot(ctx: CanvasRenderingContext2D, x: number, y: number, col: string) {
  ctx.fillStyle = col + '44'
  ctx.beginPath()
  ctx.arc(x, y, 8, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = col
  ctx.beginPath()
  ctx.arc(x, y, 4.2, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = '#ffffff'
  ctx.beginPath()
  ctx.arc(x, y, 1.8, 0, Math.PI * 2)
  ctx.fill()
}

export const ProgressChart: React.FC<{ history: ProgressSample[]; theme?: ThemeMode }> = ({
  history,
  theme = 'dark',
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const pal = palette(theme)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const { ctx, W, H } = setupCanvas(c, 175, theme)
    const padL = 46
    const padR = 16
    const padT = 14
    const padB = 18
    const pw = W - padL - padR
    const ph = H - padT - padB
    const yToPx = (v: number) => padT + ph - Math.max(0, Math.min(1, v)) * ph

    drawPhaseBands(ctx, history, padL, pw, padT, ph)

    ctx.font = '600 10px "JetBrains Mono", "DejaVu Sans Mono", monospace'
    ctx.textBaseline = 'middle'
    ;[0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = yToPx(v)
      ctx.strokeStyle = pal.grid
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(padL, y)
      ctx.lineTo(W - padR, y)
      ctx.stroke()
      ctx.fillStyle = pal.tick
      ctx.fillText(v.toFixed(2), 8, y)
    })

    if (history.length < 2) {
      ctx.fillStyle = pal.empty
      ctx.font = '500 12px "Inter", system-ui, sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText('Waiting for /policy_progress_state...', padL + pw / 2, padT + ph / 2)
      ctx.textAlign = 'left'
      return
    }

    const n = history.length
    const gate = history[n - 1].gate_threshold ?? 0.75
    const yg = yToPx(gate)
    ctx.save()
    ctx.setLineDash([7, 5])
    ctx.strokeStyle = pal.gateStroke
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(padL, yg)
    ctx.lineTo(W - padR, yg)
    ctx.stroke()
    ctx.restore()

    const grad = ctx.createLinearGradient(0, padT, 0, padT + ph)
    grad.addColorStop(0, pal.progFill0)
    grad.addColorStop(1, pal.progFill1)
    ctx.fillStyle = grad
    ctx.beginPath()
    ctx.moveTo(padL, yToPx(0))
    history.forEach((p, i) => {
      const x = padL + (i / (n - 1)) * pw
      ctx.lineTo(x, yToPx(p.progress || 0))
    })
    ctx.lineTo(padL + pw, yToPx(0))
    ctx.closePath()
    ctx.fill()

    ctx.strokeStyle = pal.progStroke
    ctx.lineWidth = 2.4
    ctx.lineJoin = 'round'
    ctx.beginPath()
    let lastX = padL
    let lastY = yToPx(0)
    history.forEach((p, i) => {
      lastX = padL + (i / (n - 1)) * pw
      lastY = yToPx(p.progress || 0)
      if (i === 0) ctx.moveTo(lastX, lastY)
      else ctx.lineTo(lastX, lastY)
    })
    ctx.stroke()
    drawGlowDot(ctx, lastX, lastY, pal.progStroke)
  }, [history, theme])

  return <canvas ref={ref} className={`w-full h-[175px] block rounded-xl border ${pal.borderCls}`} />
}

export const ClassifierChart: React.FC<{ history: ProgressSample[]; theme?: ThemeMode }> = ({
  history,
  theme = 'dark',
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const pal = palette(theme)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const { ctx, W, H } = setupCanvas(c, 170, theme)
    const padL = 78
    const padR = 16
    const padT = 18
    const padB = 20
    const pw = W - padL - padR
    const ph = H - padT - padB
    const yToPx = (k: number) => padT + ph - (k / 3.0) * ph

    drawPhaseBands(ctx, history, padL, pw, padT, ph)

    ctx.font = '700 10px "JetBrains Mono", "DejaVu Sans Mono", monospace'
    ctx.textBaseline = 'middle'
    ;[0, 1, 2, 3].forEach((k) => {
      const y = yToPx(k)
      ctx.strokeStyle = pal.grid
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(padL, y)
      ctx.lineTo(W - padR, y)
      ctx.stroke()
      ctx.fillStyle = ACCENTS[k]
      ctx.beginPath()
      ctx.arc(13, y, 3.2, 0, Math.PI * 2)
      ctx.fill()
      ctx.fillText(SHORT_NAMES[k], 21, y)
    })

    if (history.length < 2) return
    const n = history.length

    ctx.save()
    ctx.setLineDash([4, 4])
    ctx.strokeStyle = pal.tick
    ctx.lineWidth = 1.4
    ctx.beginPath()
    let started = false
    let prevY = yToPx(0)
    history.forEach((p, i) => {
      if (p.raw_state_id === null || p.raw_state_id === undefined) return
      const x = padL + (i / (n - 1)) * pw
      const y = yToPx(p.raw_state_id)
      if (!started) {
        ctx.moveTo(x, y)
        started = true
      } else {
        ctx.lineTo(x, prevY)
        ctx.lineTo(x, y)
      }
      prevY = y
    })
    ctx.stroke()
    ctx.restore()

    let lastX = padL
    let lastY = yToPx(0)
    let lastSid = 0
    for (let i = 1; i < n; i++) {
      const s0 = history[i - 1].state_id
      const s1 = history[i].state_id
      if (s0 === null || s0 === undefined || s1 === null || s1 === undefined) continue
      const x0 = padL + ((i - 1) / (n - 1)) * pw
      const x1 = padL + (i / (n - 1)) * pw
      ctx.strokeStyle = ACCENTS[s1] || pal.fallback
      ctx.lineWidth = 3
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      ctx.beginPath()
      ctx.moveTo(x0, yToPx(s0))
      ctx.lineTo(x1, yToPx(s0))
      ctx.lineTo(x1, yToPx(s1))
      ctx.stroke()
      lastX = x1
      lastY = yToPx(s1)
      lastSid = s1
    }
    drawGlowDot(ctx, lastX, lastY, ACCENTS[lastSid] || pal.fallback)
  }, [history, theme])

  return <canvas ref={ref} className={`w-full h-[170px] block rounded-xl border ${pal.borderCls}`} />
}

export const EePoseChart: React.FC<{ history: EePoseSample[]; theme?: ThemeMode }> = ({
  history,
  theme = 'dark',
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const pal = palette(theme)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const { ctx, W, H } = setupCanvas(c, 175, theme)
    const padL = 56
    const padR = 16
    const padT = 14
    const padB = 18
    const pw = W - padL - padR
    const ph = H - padT - padB

    if (history.length < 2) {
      ctx.fillStyle = pal.empty
      ctx.font = '500 12px "Inter", system-ui, sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText('Waiting for TF (base_link -> tool0) or mock pose...', padL + pw / 2, padT + ph / 2)
      ctx.textAlign = 'left'
      return
    }

    const base = history[0]
    const relPts = history.map((p) => ({
      dx: (p.x - base.x) * 1000,
      dy: (p.y - base.y) * 1000,
      dz: (p.z - base.z) * 1000,
      dtz: p.tz !== null ? (p.tz - base.z) * 1000 : null,
    }))

    let minV = -20
    let maxV = 20
    relPts.forEach((r) => {
      minV = Math.min(minV, r.dx, r.dy, r.dz, r.dtz ?? 0)
      maxV = Math.max(maxV, r.dx, r.dy, r.dz, r.dtz ?? 0)
    })
    const padSpan = Math.max(10, (maxV - minV) * 0.12)
    minV -= padSpan
    maxV += padSpan
    const yToPx = (v: number) => padT + ph - ((v - minV) / Math.max(1, maxV - minV)) * ph

    ctx.font = '600 10px "JetBrains Mono", "DejaVu Sans Mono", monospace'
    ctx.textBaseline = 'middle'
    ;[minV, 0, maxV].forEach((v) => {
      const y = yToPx(v)
      ctx.strokeStyle = v === 0 ? pal.gridZero : pal.grid
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(padL, y)
      ctx.lineTo(W - padR, y)
      ctx.stroke()
      ctx.fillStyle = pal.tick
      ctx.fillText(`${v >= 0 ? '+' : ''}${Math.round(v)}`, 6, y)
    })

    const n = relPts.length
    const drawLine = (vals: Array<number | null>, color: string, width: number, dashed = false) => {
      ctx.save()
      if (dashed) ctx.setLineDash([5, 4])
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.lineJoin = 'round'
      ctx.beginPath()
      let started = false
      let lx = padL
      let ly = yToPx(0)
      vals.forEach((v, i) => {
        if (v === null) return
        lx = padL + (i / (n - 1)) * pw
        ly = yToPx(v)
        if (!started) {
          ctx.moveTo(lx, ly)
          started = true
        } else {
          ctx.lineTo(lx, ly)
        }
      })
      ctx.stroke()
      ctx.restore()
      if (started && !dashed) {
        drawGlowDot(ctx, lx, ly, color)
      }
    }

    drawLine(relPts.map((r) => r.dx), pal.eeX, 1.7)
    drawLine(relPts.map((r) => r.dy), pal.eeY, 1.7)
    drawLine(relPts.map((r) => r.dtz), pal.eeTgtZ, 1.6, true)
    drawLine(relPts.map((r) => r.dz), pal.eeZ, 2.5)
  }, [history, theme])

  return <canvas ref={ref} className={`w-full h-[175px] block rounded-xl border ${pal.borderCls}`} />
}

export const RolloutMiniCharts: React.FC<{ detail: RolloutDetailResponse; theme?: ThemeMode }> = ({
  detail,
  theme = 'dark',
}) => {
  const ref = useRef<HTMLCanvasElement | null>(null)
  const pal = palette(theme)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const { ctx, W, H } = setupCanvas(c, 220, theme)
    const { progress, target_pose, closure, buffer } = detail.series
    const padL = 52
    const padR = 52
    const padT = 22
    const padB = 22
    const pw = W - padL - padR
    const ph = H - padT - padB

    const maxT = Math.max(
      1,
      Number(detail.summary?.duration_s || 0),
      progress[progress.length - 1]?.t || 0,
      target_pose[target_pose.length - 1]?.t || 0,
      closure[closure.length - 1]?.t || 0,
      buffer[buffer.length - 1]?.t || 0,
    )
    const xOf = (t: number) => padL + (Math.max(0, Math.min(maxT, t)) / maxT) * pw

    ctx.strokeStyle = pal.grid
    ctx.font = '600 10px "JetBrains Mono", monospace'
    ;[0, 0.25, 0.5, 0.75, 1.0].forEach((r) => {
      const y = padT + ph - r * ph
      ctx.beginPath()
      ctx.moveTo(padL, y)
      ctx.lineTo(W - padR, y)
      ctx.stroke()
    })

    // Helper for normalized curve [min..max]
    const drawNormSeries = <T,>(arr: T[], getT: (x: T) => number, getV: (x: T) => number, minV: number, maxV: number, color: string, width: number) => {
      if (arr.length < 2) return
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.beginPath()
      arr.forEach((pt, i) => {
        const x = xOf(getT(pt))
        const norm = (getV(pt) - minV) / Math.max(1e-6, maxV - minV)
        const y = padT + ph - Math.max(0, Math.min(1, norm)) * ph
        if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      })
      ctx.stroke()
    }

    // Target Z [m]
    if (target_pose.length >= 2) {
      const zs = target_pose.map((p) => p.z)
      const zMin = Math.min(...zs) - 0.02
      const zMax = Math.max(...zs) + 0.02
      drawNormSeries(target_pose, (p) => p.t, (p) => p.z, zMin, zMax, pal.eeZ, 2)
      ctx.fillStyle = pal.eeZ
      ctx.fillText(`Z ${(zMax * 1000).toFixed(0)}mm`, 4, padT + 6)
      ctx.fillText(`Z ${(zMin * 1000).toFixed(0)}mm`, 4, padT + ph)
    }

    // Hand Closure [deg]
    if (closure.length >= 2) {
      const degs = closure.map((p) => p.deg)
      const cMin = Math.min(0, ...degs)
      const cMax = Math.max(30, ...degs)
      drawNormSeries(closure, (p) => p.t, (p) => p.deg, cMin, cMax, pal.closure, 2)
      ctx.fillStyle = pal.closure
      ctx.fillText(`${cMax.toFixed(0)}°`, W - padR + 6, padT + 6)
      ctx.fillText(`${cMin.toFixed(0)}°`, W - padR + 6, padT + ph)
    }

    // Progress [0..1]
    if (progress.length >= 2) {
      drawNormSeries(progress, (p) => p.t, (p) => p.progress, 0, 1, pal.progStroke, 2.4)
    }

    ctx.fillStyle = pal.tick
    ctx.fillText('0s', padL, H - 6)
    ctx.fillText(`${maxT.toFixed(1)}s`, W - padR - 24, H - 6)
  }, [detail, theme])

  return <canvas ref={ref} className={`w-full h-[220px] block rounded-xl border ${pal.borderCls}`} />
}
