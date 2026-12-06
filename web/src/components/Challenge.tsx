import { useEffect, useMemo, useRef, useState } from 'react'
import { api, fmt, type Json, type Subject } from '../lib/api'
import { Seal, GuillocheBand } from './Seal'
import VaultField, { type PointState } from './VaultField'
import { CIForest } from './charts'

type Props = { meta: Json | null; onInspect: (ref: Subject) => void }

const FIELD_LABELS: [string, string, (v: any) => string][] = [
  ['ProductCD', 'Product code', (v) => v ?? '—'],
  ['card4', 'Card network', (v) => v ?? '—'],
  ['card6', 'Card type', (v) => v ?? '—'],
  ['P_emaildomain', 'Purchaser email', (v) => v ?? 'not given'],
  ['R_emaildomain', 'Recipient email', (v) => v ?? 'not given'],
  ['DeviceType', 'Device', (v) => v ?? 'unknown'],
  ['DeviceInfo', 'Device info', (v) => v ?? 'unknown'],
  ['id_31', 'Browser', (v) => v ?? 'unknown'],
  ['hour', 'Hour of day', (v) => (v == null ? '—' : `${String(v).padStart(2, '0')}:00`)],
  ['addr1', 'Billing region', (v) => v ?? 'missing'],
  ['dist1', 'Billing–shipping distance', (v) => (v == null ? '—' : `${v}`)],
  ['D1', 'Days since card first seen', (v) => (v == null ? '—' : `${v}`)],
  ['C1', 'Addresses linked to card', (v) => (v == null ? '—' : `${v}`)],
  ['C13', 'Card history count', (v) => (v == null ? '—' : `${v}`)],
  ['card1', 'Card bucket', (v) => (v == null ? '—' : `${v}`)],
  ['M6', 'Name match check', (v) => v ?? '—'],
]

export default function Challenge({ meta, onInspect }: Props) {
  const [session, setSession] = useState<string | null>(null)
  const [seed, setSeed] = useState<string>(() => String(1000 + Math.floor(Math.random() * 9000)))
  const [mode, setMode] = useState<'enriched' | 'random'>('enriched')
  const [draws, setDraws] = useState(0)
  const [tx, setTx] = useState<Json | null>(null)
  const [guess, setGuess] = useState<'fraud' | 'legit' | null>(null)
  const [conf, setConf] = useState(0.7)
  const [commit, setCommit] = useState<Json | null>(null)
  const [reveal, setReveal] = useState<Json | null>(null)
  const [sweeping, setSweeping] = useState(false)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [history, setHistory] = useState<Json[]>([])
  const [states, setStates] = useState<Map<number, PointState>>(new Map())
  const deskRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    api.session().then((s) => setSession(s.session_id)).catch((e) => setErr(e.message))
  }, [])

  const seedNum = seed.trim() === '' ? null : Number(seed)
  const seedOk = seedNum != null && Number.isInteger(seedNum) && seedNum >= 0

  async function draw() {
    if (!session || !seedOk) return
    setBusy(true); setErr(null)
    try {
      const d = await api.draw({ seed: seedNum!, mode, index: draws })
      setDraws((n) => n + 1)
      setTx(d); setGuess(null); setCommit(null); setReveal(null)
      setStates((m) => {
        const next = new Map(m)
        for (const [k, v] of next) if (v === 'drawn') next.delete(k)
        next.set(d.TransactionID, 'drawn')
        return next
      })
      deskRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }

  async function lock() {
    if (!session || !tx) return
    setBusy(true); setErr(null)
    try {
      const c = await api.commit({ TransactionID: tx.TransactionID, seed: seedNum,
        human_guess: guess, human_confidence: guess ? conf : null })
      setCommit(c)
    } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }

  async function doReveal() {
    if (!session || !commit) return
    setBusy(true); setErr(null)
    try {
      const r = await api.reveal({ commit_hash: commit.commit_hash })
      setSweeping(true)
      setTimeout(() => {
        setReveal(r); setSweeping(false)
        setStates((m) => new Map(m).set(r.TransactionID, r.isFraud ? 'fraud' : 'legit'))
        setHistory((h) => [{ tid: r.TransactionID, p: commit.record.prob, decision: commit.record.decision,
          human: commit.record.human_guess, truth: r.isFraud }, ...h])
      }, 900)
    } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }

  const f = tx?.features ?? {}
  const rec = commit?.record
  const board = reveal?.scoreboard
  const truthWord = reveal ? (reveal.isFraud ? 'Fraud' : 'Legitimate') : ''
  const nTest = meta?.manifest?.test?.rows

  return (
    <>
      <section className="hero" id="top" aria-labelledby="hero-title">
        <VaultField states={states} />
        <div className="hero-copy">
          <h1 id="hero-title">{nTest ? fmt.int(nTest) : 'Thousands of'} card transactions the model has never seen. Pick one.</h1>
          <p className="lede">
            Each dot is a sealed test transaction, placed by time and amount. Their labels sit in a separate
            answer key the model cannot read. Type any seed: we draw a transaction, <b>you</b> call it,
            the TabTransformer calls it, and both calls are sealed with a hash <b>before</b> the truth is opened.
          </p>
          <div className="seed-input">
            <label htmlFor="seed">Your seed</label>
            <input id="seed" inputMode="numeric" value={seed} placeholder="2026"
              onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, '').slice(0, 9))}
              onKeyDown={(e) => e.key === 'Enter' && draw()} />
            <button onClick={draw} disabled={!seedOk || !session || busy}>Draw a transaction</button>
          </div>
          {err && <p className="error" role="alert">{err}</p>}
        </div>
        <div className="hero-legend" aria-hidden="true">
          <span><i className="dot" style={{ background: 'var(--ink)', opacity: 0.5 }} />sealed</span>
          <span><i className="dot" style={{ background: 'var(--uv)' }} />drawn, not revealed</span>
          <span><i className="dot" style={{ background: 'var(--fraud)' }} />revealed fraud</span>
          <span><i className="dot" style={{ border: '2px solid var(--legit)', width: 9, height: 9 }} />revealed legitimate</span>
        </div>
      </section>

      <section className="exhibit" id="challenge" aria-labelledby="challenge-title" ref={deskRef}>
        <div className="exhibit-head">
          <h2 id="challenge-title">Call it before the model shows its hand</h2>
          <p>Make your call, then lock it. Your guess and the model's score are committed together, so neither
            side can change its answer after the label is opened.</p>
        </div>

        <div className="grid g-main-side">
          <div className="block">
            {!tx ? (
              <div className="doc" style={{ minHeight: '16rem', display: 'grid', placeItems: 'center' }}>
                <GuillocheBand seed={3} />
                <p className="empty" style={{ textAlign: 'center' }}>
                  Enter a seed above and draw a transaction.<br />
                  <span className="faint">Draws are reproducible: the same seed gives the same transactions in the same order.</span>
                </p>
              </div>
            ) : (
              <article className="doc" aria-live="polite">
                <GuillocheBand seed={tx.TransactionID % 97} />
                {sweeping && <div className="uv-sweep" style={{ animation: 'uvsweep 900ms ease-in-out forwards',
                  background: 'linear-gradient(100deg, transparent 0%, rgba(106,44,245,0.0) 35%, rgba(106,44,245,0.32) 50%, rgba(106,44,245,0) 65%, transparent 100%)',
                  backgroundSize: '300% 100%' }} />}
                <div className="doc-head">
                  <div>
                    <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>Transaction, sealed test set · draw {draws} with seed {seedNum}</div>
                    <div className="amount num">{fmt.money(f.TransactionAmt)}</div>
                  </div>
                  <span className="serial" title="TransactionID">№ {tx.TransactionID}</span>
                </div>
                <dl className="fields">
                  {FIELD_LABELS.map(([k, label, show]) => (
                    <div key={k}><dt>{label}</dt><dd title={String(f[k] ?? '')}>{show(f[k])}</dd></div>
                  ))}
                </dl>

                {!commit && (
                  <div className="verdict" style={{ display: 'grid', gap: '0.8rem' }}>
                    <div className="row">
                      <span style={{ fontWeight: 600 }}>Your call</span>
                      <button className="choice fraud" aria-pressed={guess === 'fraud'} onClick={() => setGuess('fraud')}>Fraud</button>
                      <button className="choice legit" aria-pressed={guess === 'legit'} onClick={() => setGuess('legit')}>Legitimate</button>
                      <button className="choice" aria-pressed={guess === null} onClick={() => setGuess(null)}>No call</button>
                    </div>
                    {guess && (
                      <label className="field" style={{ maxWidth: '22rem' }}>
                        How sure are you? <span className="num" style={{ color: 'var(--ink)' }}>{Math.round(conf * 100)}%</span>
                        <input type="range" min={0.5} max={1} step={0.05} value={conf} onChange={(e) => setConf(+e.target.value)} />
                      </label>
                    )}
                    <div><button onClick={lock} disabled={busy}>Lock {guess ? 'both calls' : "the model's call"}</button></div>
                  </div>
                )}

                {commit && (
                  <div className="verdict">
                    <div>
                      <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>TabTransformer</div>
                      <div style={{ fontSize: 'var(--t-xl)', fontWeight: 600 }} className="num">
                        {fmt.pct(rec.prob, 1)} <span style={{ fontSize: 'var(--t-m)', fontWeight: 500 }}>
                          {rec.decision === 'flag' ? 'flags it' : 'lets it pass'} · {rec.band} risk · set {`{${rec.conformal_set}}`}</span>
                      </div>
                    </div>
                    <div>
                      <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>You</div>
                      <div style={{ fontSize: 'var(--t-xl)', fontWeight: 600 }}>
                        {rec.human_guess ? `${rec.human_guess === 'fraud' ? 'Fraud' : 'Legitimate'} (${Math.round(rec.human_confidence * 100)}%)` : 'No call'}
                      </div>
                    </div>
                    {reveal && (
                      <div style={{ marginLeft: 'auto', textAlign: 'right' }}>
                        <div className="faint" style={{ fontSize: 'var(--t-xs)' }}>Answer key</div>
                        <div className={`truth ${reveal.isFraud ? 'fraud' : 'legit'}`}>{truthWord}</div>
                      </div>
                    )}
                  </div>
                )}
              </article>
            )}

            {commit && (
              <div className="seal" style={{ marginTop: '1.4rem' }}>
                <Seal hash={commit.commit_hash} />
                <div>
                  <div className="lock-line">Locked at {rec.ts_utc}. Commitment, SHA-256 of the record plus a session salt:</div>
                  <div className="hash">{commit.commit_hash}</div>
                  <div className="row" style={{ marginTop: '0.7rem' }}>
                    {!reveal ? (
                      <button className="uv" onClick={doReveal} disabled={busy || sweeping}>Open the answer key</button>
                    ) : (
                      <>
                        <button onClick={draw} disabled={busy}>Draw the next one</button>
                        <button className="ghost" onClick={() => onInspect({ split: 'test', tid: reveal.TransactionID })}>
                          Look inside this decision
                        </button>
                      </>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>

          <aside className="block" style={{ display: 'grid', gap: '1.6rem', alignContent: 'start' }}>
            <div className="scoreboard" aria-live="polite">
              <div>
                <div className="who">You</div>
                <div className="score num">{board ? board.human_correct : 0}<span className="of"> of {board ? board.human_answered : 0}</span></div>
                <div className="of">Brier {board?.human_brier != null ? fmt.p(board.human_brier, 3) : '—'}</div>
              </div>
              <div>
                <div className="who">TabTransformer</div>
                <div className="score num">{board ? board.model_correct : 0}<span className="of"> of {board ? board.revealed : 0}</span></div>
                <div className="of">Brier {board?.model_brier != null ? fmt.p(board.model_brier, 3) : '—'}</div>
              </div>
            </div>
            <div>
              <div className="row tight" role="radiogroup" aria-label="Draw mode">
                <button className="chip" aria-pressed={mode === 'enriched'} onClick={() => setMode('enriched')}>Half fraud</button>
                <button className="chip" aria-pressed={mode === 'random'} onClick={() => setMode('random')}>Uniform</button>
              </div>
              <p className="sidenote" style={{ marginTop: '0.7rem' }}>
                Only about {fmt.pct(meta?.manifest?.test?.prevalence, 1)} of test transactions are fraud, so a uniform
                draw of ten would usually contain none. <strong>Half fraud</strong> draws from a 50/50 pool. That makes the
                game informative but it is not the real prevalence, so the batch test below is the fair accuracy check.
              </p>
            </div>
            {history.length > 0 && (
              <table className="data" aria-label="Revealed in this session">
                <thead><tr><th>№</th><th className="r">Model</th><th>You</th><th>Truth</th></tr></thead>
                <tbody>
                  {history.slice(0, 8).map((h) => (
                    <tr key={h.tid}>
                      <td className="mono">{h.tid}</td>
                      <td className="r num">{fmt.pct(h.p, 0)} {(h.decision === 'flag') === !!h.truth ? '✓' : '✗'}</td>
                      <td>{h.human ? `${h.human === 'fraud' ? 'F' : 'L'} ${(h.human === 'fraud') === !!h.truth ? '✓' : '✗'}` : '—'}</td>
                      <td style={{ color: h.truth ? 'var(--fraud)' : 'var(--legit)', fontWeight: 600 }}>{h.truth ? 'fraud' : 'legit'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {session && (
              <p className="sidenote">
                Every commitment goes into a log that your browser holds and the server signs, so neither side can
                edit it unnoticed. <button className="linkish" onClick={() => api.downloadLog().catch((e) => setErr(e.message))}>Download
                the log with its salt</button>{' '}and recompute <span className="mono">sha256(record ‖ salt)</span> for each line. If any
                prediction had been edited after its reveal, its hash would no longer match.
              </p>
            )}
          </aside>
        </div>

        <BatchChallenge session={session} seed={seedNum} meta={meta} />
      </section>
    </>
  )
}

function BatchChallenge({ session, seed, meta }: { session: string | null; seed: number | null; meta: Json | null }) {
  const [n, setN] = useState(2000)
  const [sampling, setSampling] = useState<'random' | 'stratified' | 'enriched'>('random')
  const [batch, setBatch] = useState<Json | null>(null)
  const [res, setRes] = useState<Json | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const s = seed ?? 2026

  async function commitBatch() {
    if (!session) return
    setBusy(true); setErr(null); setRes(null)
    try { setBatch(await api.batch({ seed: s, n, sampling })) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  async function revealBatch() {
    if (!session || !batch) return
    setBusy(true); setErr(null)
    try { setRes(await api.batchReveal({ root: batch.root, probs: batch.probs })) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  const expectedFraud = Math.round(n * (meta?.manifest?.test?.prevalence ?? 0.035))
  const rows = useMemo(() => {
    if (!res) return []
    const out: Json[] = []
    if (res.offline) out.push({ label: 'Offline report, full sealed test', value: res.offline.offline_pr_auc,
      lo: res.offline.offline_ci.lo, hi: res.offline.offline_ci.hi, tone: 'ink' })
    out.push({ label: `This batch, n = ${fmt.int(res.live.n)}`, value: res.live.pr_auc, lo: res.live.pr_auc_ci?.lo, hi: res.live.pr_auc_ci?.hi, tone: 'uv' })
    return out
  }, [res])

  return (
    <div className="spaced grid g-side-main">
      <div className="block">
        <h3 className="sub">Batch test: do the live numbers match the report?</h3>
        <p className="sub-note">
          Single draws make a good game but weak evidence. A batch scores {fmt.int(n)} sealed rows at once and commits one Merkle
          root over every prediction. After the reveal, its metrics should land inside the report's confidence interval.
        </p>
        <div className="row" style={{ alignItems: 'end' }}>
          <label className="field">Rows<input type="number" min={200} max={20000} step={100} value={n} onChange={(e) => setN(+e.target.value)} /></label>
          <div className="field">
            <span>Sampling</span>
            <div className="row tight">
              {(['random', 'stratified', 'enriched'] as const).map((m) => (
                <button key={m} className="chip" aria-pressed={sampling === m} onClick={() => setSampling(m)}>{m}</button>
              ))}
            </div>
          </div>
        </div>
        <p className="sidenote" style={{ marginTop: '0.9rem' }}>
          With random sampling, {fmt.int(n)} rows hold about {expectedFraud} frauds. At n = 100 there would be only about
          {' '}{Math.round(100 * (meta?.manifest?.test?.prevalence ?? 0.035))}, and recall could swing anywhere from 0% to 100% by chance.
        </p>
        <div className="row" style={{ marginTop: '1rem' }}>
          <button onClick={commitBatch} disabled={busy || !session}>Score and commit the batch</button>
          {batch && !res && <button className="uv" onClick={revealBatch} disabled={busy}>Open the answer key</button>}
        </div>
        {err && <p className="error">{err}</p>}
        {batch && (
          <div className="seal" style={{ marginTop: '1.2rem' }}>
            <Seal hash={batch.root} size={72} />
            <div>
              <div className="lock-line">Merkle root over {fmt.int(batch.n)} predictions ({batch.depth} levels), seed {s}, {batch.sampling} sampling.
                The model flags {fmt.int(batch.flagged)}.</div>
              <div className="hash">{batch.root}</div>
            </div>
          </div>
        )}
      </div>
      <div className="block">
        {res ? (
          <>
            <CIForest rows={rows} xLabel="PR-AUC (95% bootstrap CI)" />
            <table className="data" style={{ marginTop: '1rem' }}>
              <thead><tr><th>At the pre-registered threshold</th><th className="r">This batch</th><th className="r">Offline report</th></tr></thead>
              <tbody>
                <tr><td>Fraud in batch</td><td className="r">{fmt.int(res.live.fraud)} of {fmt.int(res.live.n)}</td><td className="r">—</td></tr>
                <tr><td>Recall</td><td className="r">{fmt.pct(res.live.at_t_f1.recall)}</td><td className="r">{res.offline ? fmt.pct(res.offline.offline_recall_t_f1) : '—'}</td></tr>
                <tr><td>Precision</td><td className="r">{fmt.pct(res.live.at_t_f1.precision)}</td><td className="r">{res.offline ? fmt.pct(res.offline.offline_precision_t_f1) : '—'}</td></tr>
                <tr><td>ROC-AUC</td><td className="r">{fmt.p(res.live.roc_auc)}</td><td className="r">—</td></tr>
                <tr><td>Recall at a 2% alert budget</td><td className="r">{fmt.pct(res.live.budget_2.recall)}</td><td className="r">—</td></tr>
              </tbody>
            </table>
            {res.note && <p className="sidenote warn" style={{ marginTop: '0.8rem' }}>{res.note}</p>}
            {res.offline && (
              <p className="sidenote" style={{ marginTop: '0.8rem' }}>
                {res.offline.live_inside_live_ci_of_offline
                  ? <><strong>Consistent.</strong> The offline PR-AUC lies inside this batch's interval.</>
                  : <><strong>Outside the interval.</strong> With 1 in 20 batches this happens by chance; repeat with another seed. If it keeps happening, the app and the report disagree.</>}
              </p>
            )}
          </>
        ) : (
          <div className="empty">After the reveal, this batch's PR-AUC and its interval appear here next to the offline report.</div>
        )}
        <BlindMode seed={s} />
      </div>
    </div>
  )
}

function BlindMode({ seed }: { seed: number }) {
  return (
    <div style={{ marginTop: '2rem' }}>
      <h3 className="sub">Hold the answer key yourself</h3>
      <p className="sub-note">
        Download 500 sealed rows and their answer key as two separate files. Keep the key, upload only the rows under
        "Score a file", then grade the exported predictions against your key. The presenter never touches the labels.
      </p>
      <div className="row">
        <a className="btn ghost" href={`/api/challenge/blind/${seed}/rows?n=500`}>Rows (features only)</a>
        <a className="btn ghost" href={`/api/challenge/blind/${seed}/key?n=500`}>Answer key</a>
      </div>
    </div>
  )
}
