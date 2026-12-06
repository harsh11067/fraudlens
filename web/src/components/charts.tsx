import { useMemo, useRef, useState } from 'react'
import { fmt, type Json } from '../lib/api'
import { tooltip } from '../lib/ui'

// ---------------------------------------------------------------- scales
type Scale = ((v: number) => number) & { ticks: number[]; domain: [number, number] }

function niceTicks(a: number, b: number, n = 5): number[] {
  const span = b - a
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)))
  const err = (span / n) / step0
  const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1)
  const out: number[] = []
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}

function linear(d: [number, number], r: [number, number], n = 5): Scale {
  const f = ((v: number) => r[0] + ((v - d[0]) / (d[1] - d[0] || 1)) * (r[1] - r[0])) as Scale
  f.ticks = niceTicks(d[0], d[1], n)
  f.domain = d
  return f
}

function log10(d: [number, number], r: [number, number]): Scale {
  const l0 = Math.log10(d[0]), l1 = Math.log10(d[1])
  const f = ((v: number) => r[0] + ((Math.log10(v) - l0) / (l1 - l0)) * (r[1] - r[0])) as Scale
  const t: number[] = []
  for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) for (const m of [1, 2, 5]) {
    const v = m * 10 ** e
    if (v >= d[0] * 0.999 && v <= d[1] * 1.001) t.push(v)
  }
  f.ticks = t
  f.domain = d
  return f
}

const tickFmt = (v: number) => (Math.abs(v) >= 1000 ? v.toLocaleString('en-US') : Math.abs(v) < 1 && v !== 0 ? String(+v.toFixed(3)) : String(v))

// ---------------------------------------------------------------- line chart with crosshair tooltip
export type Series = { name: string; color: string; points: { x: number; y: number; lo?: number; hi?: number }[]; hollow?: boolean; dash?: boolean; width?: number }

export function LineChart({ series, xLabel, yLabel, xLog = false, xDomain, yDomain, height = 300, refLines = [], xFmt = tickFmt, yFmt = tickFmt, legend = true, endLabels = true }: {
  series: Series[]; xLabel: string; yLabel: string; xLog?: boolean; xDomain?: [number, number]; yDomain?: [number, number]
  height?: number; refLines?: { x?: number; y?: number; label: string }[]; xFmt?: (v: number) => string; yFmt?: (v: number) => string
  legend?: boolean; endLabels?: boolean
}) {
  const W = 640, H = height, m = { t: 14, r: endLabels ? 118 : 18, b: 44, l: 52 }
  const all = series.flatMap((s) => s.points)
  const xd: [number, number] = xDomain ?? [Math.min(...all.map((p) => p.x)), Math.max(...all.map((p) => p.x))]
  const yd: [number, number] = yDomain ?? [Math.min(0, ...all.map((p) => p.lo ?? p.y)), Math.max(...all.map((p) => p.hi ?? p.y)) * 1.05]
  const x = xLog ? log10(xd, [m.l, W - m.r]) : linear(xd, [m.l, W - m.r], 6)
  const y = linear(yd, [H - m.b, m.t], 5)
  const svgRef = useRef<SVGSVGElement | null>(null)
  const [hx, setHx] = useState<number | null>(null)
  const xs = useMemo(() => Array.from(new Set(all.map((p) => p.x))).sort((a, b) => a - b), [series])

  const onMove = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect()
    const px = ((e.clientX - r.left) / r.width) * W
    let best = xs[0], bd = Infinity
    for (const v of xs) { const d = Math.abs(x(v) - px); if (d < bd) { bd = d; best = v } }
    setHx(best)
    const rows = series.map((s) => {
      const p = s.points.reduce((a, b) => (Math.abs(b.x - best) < Math.abs(a.x - best) ? b : a))
      return `<div class="t-row"><span><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${s.color};margin-right:6px"></i>${s.name}</span><b>${yFmt(p.y)}${p.lo != null ? ` <span style="opacity:.7">[${yFmt(p.lo)}, ${yFmt(p.hi!)}]</span>` : ''}</b></div>`
    }).join('')
    tooltip.show(e.clientX, e.clientY, `<div style="opacity:.75;margin-bottom:4px">${xLabel}: ${xFmt(best)}</div>${rows}`)
  }
  const path = (s: Series) => s.points.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)} ${y(p.y).toFixed(1)}`).join('')
  const band = (s: Series) => {
    const pts = s.points.filter((p) => p.lo != null)
    if (!pts.length) return ''
    return pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.x)} ${y(p.hi!)}`).join('') + pts.slice().reverse().map((p) => `L${x(p.x)} ${y(p.lo!)}`).join('') + 'Z'
  }
  // end labels, nudged apart when they would collide
  const ends = series.map((s) => ({ s, y: y(s.points[s.points.length - 1].y) })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14

  return (
    <div className="chart">
      {legend && series.length > 1 && (
        <div className="legend">{series.map((s) => <span key={s.name}><i className={s.hollow ? 'dot' : ''} style={{ color: s.color, background: s.hollow ? 'transparent' : s.color, border: s.hollow ? `2px solid ${s.color}` : undefined }} />{s.name}</span>)}</div>
      )}
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} onPointerMove={onMove} onPointerLeave={() => { setHx(null); tooltip.hide() }} role="img" aria-label={`${yLabel} by ${xLabel}`}>
        <g className="grid">{y.ticks.map((t) => <line key={t} x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />)}</g>
        <g className="tick">
          {y.ticks.map((t) => <text key={t} x={m.l - 8} y={y(t) + 4} textAnchor="end">{yFmt(t)}</text>)}
          {x.ticks.map((t) => <text key={t} x={x(t)} y={H - m.b + 18} textAnchor="middle">{xFmt(t)}</text>)}
        </g>
        <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke="var(--ink-3)" />
        <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">{xLabel}</text>
        <text className="axis-title" transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {refLines.map((r, i) => r.y != null ? (
          <g key={i}><line x1={m.l} x2={W - m.r} y1={y(r.y)} y2={y(r.y)} stroke="var(--ink-3)" strokeDasharray="1 3" />
            <text className="label light" x={m.l + 6} y={y(r.y) - 5}>{r.label}</text></g>
        ) : (
          <g key={i}><line x1={x(r.x!)} x2={x(r.x!)} y1={m.t} y2={H - m.b} stroke="var(--ink-3)" strokeDasharray="1 3" />
            <text className="label light" x={x(r.x!) + 5} y={m.t + 10}>{r.label}</text></g>
        ))}
        {series.map((s) => <path key={`b${s.name}`} d={band(s)} fill={s.color} opacity={0.1} />)}
        {series.map((s) => <path key={s.name} d={path(s)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dash ? '5 4' : undefined} />)}
        {series.map((s) => s.points.length <= 12 && s.points.map((p, i) => (
          <circle key={`${s.name}${i}`} cx={x(p.x)} cy={y(p.y)} r={4.5} fill={s.hollow ? 'var(--paper)' : s.color} stroke={s.hollow ? s.color : 'var(--paper)'} strokeWidth={2} />
        )))}
        {hx != null && <line x1={x(hx)} x2={x(hx)} y1={m.t} y2={H - m.b} stroke="var(--ink)" strokeOpacity={0.35} />}
        {endLabels && ends.map(({ s, y: yy }) => <text key={s.name} className="label" x={W - m.r + 8} y={yy + 4}>{s.name}</text>)}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- dot + whisker rows (forest plot)
export type CIRow = { label: string; value: number; lo?: number; hi?: number; tone?: string; note?: string }
export function CIForest({ rows, xLabel, zero, domain, fmtV = (v: number) => fmt.p(v, 3) }: {
  rows: CIRow[] | Json[]
  xLabel: string; zero?: number; domain?: [number, number]; fmtV?: (v: number) => string
}) {
  const W = 640, rowH = 34, m = { t: 8, r: 70, b: 40, l: 230 }
  const H = m.t + rows.length * rowH + m.b
  rows = rows as CIRow[]
  const lo = Math.min(...rows.map((r) => r.lo ?? r.value), zero ?? Infinity)
  const hi = Math.max(...rows.map((r) => r.hi ?? r.value), zero ?? -Infinity)
  const pad = (hi - lo) * 0.12 || 0.01
  const x = linear(domain ?? [lo - pad, hi + pad], [m.l, W - m.r], 5)
  const color = (t?: string) => t === 'uv' ? 'var(--uv)' : t === 'partner' ? 'var(--partner)' : t === 'fraud' ? 'var(--fraud)' : t === 'legit' ? 'var(--legit)' : 'var(--ink)'
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={xLabel}>
        <g className="grid">{x.ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} />)}</g>
        <g className="tick">{x.ticks.map((t) => <text key={t} x={x(t)} y={H - m.b + 17} textAnchor="middle">{tickFmt(t)}</text>)}</g>
        <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">{xLabel}</text>
        {zero != null && <line x1={x(zero)} x2={x(zero)} y1={m.t} y2={H - m.b} stroke="var(--ink)" strokeWidth={1} />}
        {(rows as CIRow[]).map((r, i) => {
          const cy = m.t + i * rowH + rowH / 2
          return (
            <g key={r.label}
              onPointerMove={(e) => tooltip.show(e.clientX, e.clientY, `<b>${r.label}</b><div class="t-row"><span>value</span><b>${fmtV(r.value)}</b></div>${r.lo != null ? `<div class="t-row"><span>95% CI</span><b>[${fmtV(r.lo)}, ${fmtV(r.hi!)}]</b></div>` : ''}${r.note ? `<div style="opacity:.75">${r.note}</div>` : ''}`)}
              onPointerLeave={() => tooltip.hide()}>
              <rect x={0} y={cy - rowH / 2} width={W} height={rowH} fill="transparent" />
              <text className="label light" x={m.l - 12} y={cy + 4} textAnchor="end">{r.label}</text>
              {r.lo != null && <line x1={x(r.lo)} x2={x(r.hi!)} y1={cy} y2={cy} stroke={color(r.tone)} strokeWidth={2} strokeLinecap="round" />}
              <circle cx={x(r.value)} cy={cy} r={5} fill={color(r.tone)} stroke="var(--paper)" strokeWidth={2} />
              <text className="label" x={W - m.r + 8} y={cy + 4}>{fmtV(r.value)}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- diverging bars (occlusion)
export function DeltaBars({ rows, unit = 'probability' }: { rows: { feature: string; delta: number; kind?: string }[]; unit?: string }) {
  const W = 640, rowH = 26, m = { t: 6, r: 64, b: 30, l: 250 }
  const H = m.t + rows.length * rowH + m.b
  const mx = Math.max(0.01, ...rows.map((r) => Math.abs(r.delta)))
  const x = linear([-mx, mx], [m.l, W - m.r], 4)
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Occlusion importance">
        <g className="grid">{x.ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} />)}</g>
        <g className="tick">{x.ticks.map((t) => <text key={t} x={x(t)} y={H - m.b + 16} textAnchor="middle">{fmt.signed(t, 2)}</text>)}</g>
        <line x1={x(0)} x2={x(0)} y1={m.t} y2={H - m.b} stroke="var(--ink)" />
        {rows.map((r, i) => {
          const cy = m.t + i * rowH + rowH / 2
          const x0 = x(0), x1 = x(r.delta)
          const w = Math.abs(x1 - x0)
          const toFraud = r.delta > 0
          return (
            <g key={r.feature + i}
              onPointerMove={(e) => tooltip.show(e.clientX, e.clientY, `<b>${r.feature}</b><div>${toFraud ? 'Pushes towards fraud' : 'Pushes towards legitimate'}: removing it changes the ${unit} by ${fmt.signed(-r.delta, 3)}</div>`)}
              onPointerLeave={() => tooltip.hide()}>
              <rect x={0} y={cy - rowH / 2} width={W} height={rowH} fill="transparent" />
              <text className="label light" x={m.l - 10} y={cy + 4} textAnchor="end">{r.feature.length > 34 ? r.feature.slice(0, 33) + '…' : r.feature}</text>
              <rect x={Math.min(x0, x1)} y={cy - 8} width={Math.max(w, 1)} height={16} rx={2}
                fill={toFraud ? 'var(--fraud)' : 'var(--legit)'} />
              <text className="label" x={toFraud ? x1 + 6 : x1 - 6} y={cy + 4} textAnchor={toFraud ? 'start' : 'end'}>{fmt.signed(r.delta, 3)}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}

// ---------------------------------------------------------------- reliability diagram
export function Reliability({ bins }: { bins: Json[] }) {
  const pts = bins.map((b) => ({ x: Math.max(b.pred, 1e-4), y: Math.max(b.obs, 1e-4), n: b.n }))
  const W = 640, H = 320, m = { t: 14, r: 18, b: 44, l: 52 }
  const lo = 1e-3
  const x = log10([lo, 1], [m.l, W - m.r]), y = log10([lo, 1], [H - m.b, m.t])
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Reliability diagram">
        <g className="grid">{y.ticks.filter((t) => [0.001, 0.01, 0.1, 1].includes(t)).map((t) => <line key={t} x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />)}</g>
        <g className="tick">
          {[0.001, 0.01, 0.1, 1].map((t) => <text key={`y${t}`} x={m.l - 8} y={y(t) + 4} textAnchor="end">{fmt.pct(t, t < 0.01 ? 1 : 0)}</text>)}
          {[0.001, 0.01, 0.1, 1].map((t) => <text key={`x${t}`} x={x(t)} y={H - m.b + 18} textAnchor="middle">{fmt.pct(t, t < 0.01 ? 1 : 0)}</text>)}
        </g>
        <line x1={x(lo)} y1={y(lo)} x2={x(1)} y2={y(1)} stroke="var(--ink-3)" strokeDasharray="1 3" />
        <text className="label light" x={x(0.25)} y={y(0.5) - 6} textAnchor="end">perfect calibration</text>
        <path d={pts.map((p, i) => `${i ? 'L' : 'M'}${x(Math.max(p.x, lo))} ${y(Math.max(p.y, lo))}`).join('')} fill="none" stroke="var(--ink)" strokeWidth={2} />
        {pts.map((p, i) => (
          <circle key={i} cx={x(Math.max(p.x, lo))} cy={y(Math.max(p.y, lo))} r={4.5} fill="var(--ink)" stroke="var(--paper)" strokeWidth={2}
            onPointerMove={(e) => tooltip.show(e.clientX, e.clientY, `<div class="t-row"><span>predicted</span><b>${fmt.pct(p.x, 2)}</b></div><div class="t-row"><span>observed</span><b>${fmt.pct(p.y, 2)}</b></div><div class="t-row"><span>rows</span><b>${fmt.int(p.n)}</b></div>`)}
            onPointerLeave={() => tooltip.hide()} />
        ))}
        <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">Predicted fraud probability (bin mean, log scale)</text>
        <text className="axis-title" transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">Observed fraud rate</text>
      </svg>
    </div>
  )
}
