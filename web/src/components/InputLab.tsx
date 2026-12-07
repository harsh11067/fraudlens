import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmt, type Json, type Subject } from '../lib/api'
import { useAsync } from '../lib/ui'
import { DeltaBars } from './charts'
import { GuillocheBand } from './Seal'

type Fields = Record<string, string | number | null>
type Trace = { p: number; changes: string[] }

const START: Fields = {
  TransactionAmt: 49, ProductCD: 'W', card4: 'visa', card6: 'debit', P_emaildomain: 'gmail.com', R_emaildomain: null,
  device: null, addr1: null, dist1: null, D1: null, hour: 14, cnt_1h: 0, cnt_24h: 0, cnt_7d: 0,
}

// Starting points a person can edit from. Each one changes a few fields of the ordinary purchase.
const EXAMPLES: [string, Fields][] = [
  ['Ordinary purchase', {}],
  ['New card at 3 am', { D1: 0, hour: 3, P_emaildomain: 'anonymous.com', card6: 'credit' }],
  ['Burst of payments', { TransactionAmt: 9.99, cnt_1h: 6, cnt_24h: 14, cnt_7d: 20 }],
  ['Large purchase on a phone', { TransactionAmt: 1450, ProductCD: 'C', device: 'Samsung phone, Chrome', card6: 'credit', D1: 2 }],
]

const LABELS: Record<string, string> = {
  TransactionAmt: 'amount', ProductCD: 'product', card4: 'network', card6: 'card type', P_emaildomain: 'purchaser email',
  R_emaildomain: 'recipient email', device: 'device', addr1: 'billing region', dist1: 'distance', D1: 'card age',
  hour: 'hour', cnt_1h: 'payments in the past hour', cnt_24h: 'payments in the past day', cnt_7d: 'payments in the past week',
}

const show = (k: string, v: Fields[string]) =>
  v == null || v === '' ? (k === 'D1' ? 'typical' : 'none') : k === 'TransactionAmt' ? fmt.money(Number(v)) : k === 'hour' ? `${String(v).padStart(2, '0')}:00`
    : k === 'D1' ? `${v} days` : k === 'addr1' ? (v === 'unknown' ? 'a rare region' : `region ${v}`) : String(v)

function diff(a: Fields, b: Fields): string[] {
  return Object.keys(LABELS).filter((k) => (a[k] ?? null) !== (b[k] ?? null)).map((k) => `${LABELS[k]} ${show(k, a[k])} → ${show(k, b[k])}`)
}

/** Probability on a logit axis: the region a fraud team argues about (1% to 99%) gets most of the width. */
function RiskScale({ p, trail, th, bands }: { p: number | null; trail: number[]; th: number; bands: Json }) {
  const W = 640, H = 128, L = 18, R = 18, base = 78
  const lo = Math.log(0.0005 / 0.9995), hi = Math.log(0.9995 / 0.0005)
  const x = (q: number) => { const c = Math.min(0.9995, Math.max(0.0005, q)); return L + ((Math.log(c / (1 - c)) - lo) / (hi - lo)) * (W - L - R) }
  const ticks = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99]
  const minor = [0.002, 0.003, 0.004, 0.03, 0.04, 0.3, 0.4, 0.6, 0.7, 0.98]
  const zones: [number, number, string, string][] = [
    [bands.t_b5 ?? 1, bands.t_b2 ?? 1, 'elevated', 'color-mix(in oklab, var(--gold) 16%, transparent)'],
    [bands.t_b2 ?? 1, bands.t_b1 ?? 1, 'high', 'color-mix(in oklab, var(--fraud) 14%, transparent)'],
    [bands.t_b1 ?? 1, 0.9995, 'critical', 'color-mix(in oklab, var(--fraud) 26%, transparent)'],
  ]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="risk-scale" role="img"
      aria-label={p == null ? 'risk scale' : `Fraud probability ${(p * 100).toFixed(2)} percent on a scale from 0.05 to 99.95 percent`}>
      {zones.filter(([a, b]) => b > a).map(([a, b, name, fill]) => (
        <g key={name}>
          <rect x={x(a)} y={base - 30} width={x(b) - x(a)} height={30} fill={fill} />
          <text x={(x(a) + x(b)) / 2} y={base - 34} textAnchor="middle" className="zone">{name}</text>
        </g>
      ))}
      <line x1={L} x2={W - R} y1={base} y2={base} stroke="var(--ink)" />
      {minor.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={base} y2={base + 4} stroke="var(--ink-3)" strokeWidth={0.6} />)}
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={base} y2={base + 8} stroke="var(--ink)" strokeWidth={0.8} />
          <text x={x(t)} y={base + 22} textAnchor="middle" className="tick">{t < 0.01 ? `${(t * 100).toFixed(1)}%` : `${Math.round(t * 100)}%`}</text>
        </g>
      ))}
      <line x1={x(th)} x2={x(th)} y1={base - 56} y2={base + 8} stroke="var(--fraud)" strokeWidth={1.4} />
      <text x={x(th) + 5} y={base - 50} className="flag">flag above {fmt.pct(th, 0)}</text>
      {trail.map((q, i) => (
        <g key={i} opacity={0.25 + (0.5 * (i + 1)) / Math.max(1, trail.length)}>
          <line x1={x(q)} x2={x(q)} y1={base - 22} y2={base} stroke="var(--ink-2)" strokeWidth={1} />
          <text x={x(q)} y={base + 40} textAnchor="middle" className="trace-n">{i + 1}</text>
        </g>
      ))}
      {p != null && (
        <g className="needle" style={{ transform: `translateX(${x(p)}px)` }}>
          <line x1={0} x2={0} y1={base - 46} y2={base + 10} stroke="var(--uv)" strokeWidth={2} />
          <circle cx={0} cy={base - 46} r={3.4} fill="var(--uv)" />
        </g>
      )}
    </svg>
  )
}

export default function InputLab({ onInspect }: { onInspect: (s: Subject) => void }) {
  const opts = useAsync(() => api.inputOptions(), [])
  const o = (opts.data ?? {}) as Json
  const [fields, setFields] = useState<Fields>(START)
  const [ex, setEx] = useState<Json | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [traces, setTraces] = useState<Trace[]>([])
  const [nonce, setNonce] = useState(0)
  const last = useRef<{ fields: Fields; p: number } | null>(null)
  const seq = useRef(0)

  const body = useMemo(() => {
    const out: Json = {}
    for (const [k, v] of Object.entries(fields)) {
      if (v == null || v === '') continue
      if (k.startsWith('cnt_') && !o.history_fields) continue
      out[k] = v
    }
    return out
  }, [fields, o.history_fields])

  useEffect(() => {
    if (!o.available) return
    const id = ++seq.current
    setBusy(true)
    const t = setTimeout(() => {
      api.explain({ fields: body }).then((r) => {
        if (id !== seq.current) return
        setEx(r); setErr(null)
        const prev = last.current
        if (prev) {
          const changes = diff(prev.fields, fields)
          if (changes.length) setTraces((ts) => [{ p: r.prob, changes }, ...ts].slice(0, 7))
        } else {
          setTraces([{ p: r.prob, changes: ['starting point'] }])
        }
        last.current = { fields, p: r.prob }
      }, (e) => { if (id === seq.current) setErr(e.message) }).finally(() => { if (id === seq.current) setBusy(false) })
    }, 260)
    return () => clearTimeout(t)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [body, o.available, nonce])

  const set = (k: string, v: Fields[string]) => setFields((f) => ({ ...f, [k]: v }))
  const product = String(fields.ProductCD ?? 'W')
  const typicalAge = o.D1_typical?.[product]
  const sourceName = o.source === 'ieee' ? 'IEEE-CIS (real card transactions)' : o.source === 'synth' ? 'FraudLens-Synth (simulated)' : o.source

  if (opts.error) return null
  return (
    <section className="exhibit" id="write" aria-labelledby="write-title">
      <div className="exhibit-head">
        <h2 id="write-title">Write a transaction and watch the model read it</h2>
        <p>Fill in a card payment the way it reaches a bank. Every change is scored through the same code that scored the
          sealed test, and the scale keeps a mark for each edit, so you can see which of your choices moved the risk.</p>
      </div>

      <div className="row tight" style={{ marginBottom: '1.1rem' }}>
        <span className="faint" style={{ fontSize: 'var(--t-s)', marginRight: '0.3rem' }}>Start from</span>
        {EXAMPLES.filter(([, ch]) => o.history_fields || !Object.keys(ch).some((k) => k.startsWith('cnt_'))).map(([name, ch]) => (
          <button key={name} className="chip" onClick={() => setFields({ ...START, ...ch })}>{name}</button>
        ))}
      </div>

      <div className="grid g-main-side">
        <div className="doc slip">
          <GuillocheBand seed={7} />
          <div className="doc-head">
            <div>
              <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>Card-not-present payment</div>
              <label className="amount-entry">
                <span aria-hidden="true">$</span>
                <input type="number" min={0.01} step={0.01} value={fields.TransactionAmt ?? ''} aria-label="Amount in dollars"
                  onChange={(e) => set('TransactionAmt', e.target.value === '' ? null : Number(e.target.value))} />
              </label>
            </div>
            <div className="hour-pick" role="group" aria-label="Hour of the day">
              <div className="faint" style={{ fontSize: 'var(--t-xs)', marginBottom: '0.3rem' }}>at {show('hour', fields.hour)}</div>
              <div className="hours">
                {Array.from({ length: 24 }, (_, h) => (
                  <button key={h} aria-pressed={fields.hour === h} aria-label={`${h}:00`} title={`${String(h).padStart(2, '0')}:00`}
                    className={h % 6 === 0 ? 'mark' : ''} onClick={() => set('hour', h)} />
                ))}
              </div>
              <div className="hour-axis faint" aria-hidden="true"><span>00</span><span>06</span><span>12</span><span>18</span><span>23</span></div>
            </div>
          </div>

          <div className="slip-grid">
            <Pick label="Product" k="ProductCD" values={o.ProductCD} f={fields} set={set} />
            <Pick label="Card network" k="card4" values={o.card4} f={fields} set={set} />
            <Pick label="Card type" k="card6" values={o.card6} f={fields} set={set} />
            <Choose label="Purchaser email" k="P_emaildomain" values={o.P_emaildomain} f={fields} set={set} none="no email given" />
            <Choose label="Recipient email" k="R_emaildomain" values={o.R_emaildomain} f={fields} set={set} none="no email given" />
            <Choose label="Device" k="device" values={o.device} f={fields} set={set} none="no device information" />
            <Choose label="Billing region" k="addr1" values={o.addr1} f={fields} set={set} none="no billing address"
              extra={[['unknown', 'a rare region']]} fmtv={(v) => `region ${v}`} />
            <label className="field">
              <span>Card age: {fields.D1 == null ? <>typical for {product} ({typicalAge != null ? `${Math.round(typicalAge)} days` : '—'})</> : `${fields.D1} days since first use`}</span>
              <input type="range" min={0} max={640} step={1} value={Number(fields.D1 ?? typicalAge ?? 0)}
                onChange={(e) => set('D1', Number(e.target.value))} />
            </label>
            <label className="field">
              <span>Distance from billing address (optional)</span>
              <input type="number" min={0} step={1} placeholder="unknown" value={fields.dist1 ?? ''}
                onChange={(e) => set('dist1', e.target.value === '' ? null : Number(e.target.value))} />
            </label>
            {o.history_fields && (
              <fieldset className="history">
                <legend>Earlier payments on this card</legend>
                {([['cnt_1h', 'past hour'], ['cnt_24h', 'past day'], ['cnt_7d', 'past week']] as const).map(([k, name]) => (
                  <label key={k} className="field">
                    <span>{name}</span>
                    <input type="number" min={0} max={200} step={1} value={fields[k] ?? 0}
                      onChange={(e) => set(k, Math.max(0, Number(e.target.value)))} />
                  </label>
                ))}
              </fieldset>
            )}
          </div>
          <p className="slip-foot faint">
            Columns nobody types (C counters, D timedeltas, M flags, V features, identity) take the typical value for
            product {product} in the training data. The card is one the model has not seen, like a new customer's.
          </p>
        </div>

        <aside className="block" aria-live="polite">
          {!o.available && !opts.loading && <p className="empty">This model has no input template yet: run the web export.</p>}
          {ex && (
            <>
              <div className="lab-read">
                <div className="lab-p num">{fmt.pct(ex.prob, ex.prob < 0.01 ? 2 : 1)}</div>
                <div>
                  <div className={`lab-decision ${ex.decision}`}>{ex.decision === 'flag' ? 'Flagged for review' : 'Passed'}</div>
                  <div className="faint" style={{ fontSize: 'var(--t-s)' }}>risk band: {ex.band}{busy ? ' · scoring…' : ''}</div>
                </div>
              </div>
              <RiskScale p={ex.prob} trail={traces.slice(1).map((t) => t.p).reverse()} th={o.threshold ?? 0.5} bands={o.bands ?? {}} />
              <ol className="traces" aria-label="Your edits, newest first">
                {traces.map((t, i) => {
                  const prev = traces[i + 1]?.p
                  const d = prev == null ? null : t.p - prev
                  return (
                    <li key={traces.length - i}>
                      <span className="trace-n">{traces.length - i}</span>
                      <span className="trace-what">{t.changes.join('; ')}</span>
                      <span className={`num trace-d ${d == null ? '' : d > 0 ? 'up' : d < 0 ? 'down' : ''}`}>
                        {d == null ? fmt.pct(t.p, 2) : Math.abs(d) < 5e-5 ? 'no change' : `${d > 0 ? '+' : '−'}${(Math.abs(d) * 100).toFixed(2)} pts`}
                      </span>
                    </li>
                  )
                })}
              </ol>
              {ex.conformal_set && (
                <p className="sidenote" style={{ margin: '1rem 0' }}>
                  <strong>Conformal set at 90%: {`{${ex.conformal_set}}`}.</strong>{' '}
                  {ex.conformal_set === 'uncertain' ? 'Both labels are plausible here: a reviewer should look.'
                    : ex.conformal_set === 'outlier' ? 'Neither label is typical of this score: the model has rarely seen anything like it.'
                      : `Only "${ex.conformal_set}" is plausible at this level.`}
                </p>
              )}
              <h3 className="sub" style={{ marginTop: '1.4rem' }}>What moved it</h3>
              <DeltaBars rows={ex.occlusion.slice(0, 8).map((r: Json) => ({ feature: r.feature, delta: r.delta }))} />
              <div className="row" style={{ marginTop: '1rem' }}>
                <button onClick={() => onInspect({ split: 'typed', fields: body })}>Open it inside the model</button>
                <button className="ghost" onClick={() => { setFields(START); setTraces([]); last.current = null; setNonce((n) => n + 1) }}>Start again</button>
              </div>
              <p className="faint" style={{ fontSize: 'var(--t-xs)', marginTop: '0.9rem' }}>
                Scored by run <span className="mono">{o.run_id}</span>, trained on {sourceName}. This transaction never
                happened, so it has no true label: the page shows how the model behaves, not whether it is right.
              </p>
            </>
          )}
          {err && <p className="error">{err}</p>}
        </aside>
      </div>
    </section>
  )
}

function Pick({ label, k, values, f, set }: { label: string; k: string; values?: (string | number)[]; f: Fields; set: (k: string, v: Fields[string]) => void }) {
  return (
    <div className="field" role="group" aria-label={label}>
      <span>{label}</span>
      <div className="chips">
        {(values ?? []).map((v) => (
          <button key={String(v)} className="chip" aria-pressed={f[k] === v} onClick={() => set(k, v)}>{String(v)}</button>
        ))}
      </div>
    </div>
  )
}

function Choose({ label, k, values, f, set, none, extra = [], fmtv = (v) => String(v) }: {
  label: string; k: string; values?: (string | number)[]; f: Fields; set: (k: string, v: Fields[string]) => void
  none: string; extra?: [string, string][]; fmtv?: (v: string | number) => string
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={f[k] == null ? '' : String(f[k])} onChange={(e) => {
        const raw = e.target.value
        const num = values?.find((v) => String(v) === raw)
        set(k, raw === '' ? null : num ?? raw)
      }}>
        <option value="">{none}</option>
        {(values ?? []).map((v) => <option key={String(v)} value={String(v)}>{fmtv(v)}</option>)}
        {extra.map(([v, name]) => <option key={v} value={v}>{name}</option>)}
      </select>
    </label>
  )
}
