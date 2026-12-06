import { useState } from 'react'
import { api, fmt, type Json } from '../lib/api'

const MAX_BYTES = 4 * 2 ** 20   // hosted functions accept request bodies up to 4.5 MB

export default function ScoreFile() {
  const [res, setRes] = useState<Json | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [drag, setDrag] = useState(false)

  async function handle(file: File | undefined) {
    if (!file) return
    if (file.size > MAX_BYTES) {
      setRes(null); setErr(`That file is ${(file.size / 2 ** 20).toFixed(1)} MB. The limit is 4 MB, about 2,000 IEEE-CIS rows: split it and score the parts.`)
      return
    }
    setBusy(true); setErr(null); setRes(null)
    try { setRes(await api.score(file)) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  function exportCsv() {
    if (!res) return
    const lines = ['TransactionID,prob,band,decision,conformal_set,model_run_id',
      ...res.rows.map((r: Json) => `${r.TransactionID},${r.prob},${r.band},${r.decision},${r.conformal_set},${res.run_id}`)]
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }))
    a.download = 'fraudlens_predictions.csv'; a.click()
  }
  const rep = res?.report

  return (
    <section className="exhibit" id="score" aria-labelledby="score-title">
      <div className="exhibit-head">
        <h2 id="score-title">Score a file of your own</h2>
        <p>Upload a CSV in IEEE-CIS transaction format, for example the rows file from the blind test above. If it contains an
          <span className="mono"> isFraud</span> column, that column is removed before scoring and used only to grade the result.</p>
      </div>
      <div className="grid g-side-main">
        <div className="block">
          <label onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); handle(e.dataTransfer.files[0]) }}
            style={{ display: 'grid', placeItems: 'center', minHeight: '12rem', border: `1.5px dashed ${drag ? 'var(--uv)' : 'var(--ink-3)'}`,
              borderRadius: 4, cursor: 'pointer', textAlign: 'center', padding: '1.5rem', background: drag ? 'color-mix(in oklab, var(--uv) 5%, transparent)' : 'transparent' }}>
            <input type="file" accept=".csv,text/csv" className="sr-only" onChange={(e) => handle(e.target.files?.[0])} />
            <span>{busy ? 'Scoring…' : <><b>Drop a CSV here</b><br /><span className="muted">or click to choose a file</span></>}</span>
          </label>
          <p className="sidenote" style={{ marginTop: '1rem' }}>Files up to 4 MB are processed in memory and not stored. An ordinary bank statement will be
            rejected: the model needs the IEEE-CIS fields, and it never guesses a mapping between columns.</p>
          {err && <p className="error" role="alert">{err}</p>}
        </div>
        <div className="block">
          {rep ? (
            <>
              <p className="num">
                {fmt.int(rep.rows)} rows, {rep.columns} columns{rep.rejected_rows ? `, ${rep.rejected_rows} rejected (amount ≤ 0, missing or duplicate ID)` : ''}.
                {rep.labels_withheld && <b> Labels were found and withheld from the model.</b>}
              </p>
              <div className="row" style={{ marginBottom: '1rem' }}>
                {['critical', 'high', 'elevated', 'low'].map((b) => (
                  <span key={b} className="badge" style={{ color: b === 'critical' ? 'var(--fraud)' : b === 'low' ? 'var(--ink-3)' : 'var(--ink)' }}>
                    {b} {fmt.int(rep.band_counts?.[b] ?? 0)}</span>
                ))}
                <button className="small ghost" onClick={exportCsv}>Export predictions</button>
              </div>
              {rep.metrics && (
                <table className="data" style={{ marginBottom: '1rem' }}>
                  <tbody>
                    <tr><td>PR-AUC</td><td className="r">{fmt.p(rep.metrics.pr_auc, 4)}{rep.metrics.pr_auc_ci && ` (${fmt.p(rep.metrics.pr_auc_ci.lo)} to ${fmt.p(rep.metrics.pr_auc_ci.hi)})`}</td></tr>
                    <tr><td>ROC-AUC</td><td className="r">{fmt.p(rep.metrics.roc_auc, 4)}</td></tr>
                    <tr><td>Recall / precision at the threshold</td><td className="r">{fmt.pct(rep.metrics.at_t_f1.recall)} / {fmt.pct(rep.metrics.at_t_f1.precision)}</td></tr>
                    <tr><td>Fraud in file</td><td className="r">{fmt.int(rep.metrics.fraud)}</td></tr>
                  </tbody>
                </table>
              )}
              {rep.metrics?.small_sample_warning && <p className="sidenote warn">Fewer than 30 frauds: these metrics are too noisy to compare with the report.</p>}
              <p className="faint" style={{ fontSize: 'var(--t-s)' }}>
                Unknown categories per row: {fmt.p(rep.unknown_tokens_mean, 2)} · rows without identity fields: {fmt.pct(rep.identity_missing_share, 0)}
                {rep.missing_model_columns?.length ? ` · ${rep.missing_model_columns.length} model columns absent, treated as missing` : ''}
              </p>
              <div style={{ maxHeight: '22rem', overflow: 'auto' }}>
                <table className="data">
                  <thead><tr><th>TransactionID</th><th className="r">probability</th><th>band</th><th>conformal set</th><th className="r">unknown</th></tr></thead>
                  <tbody>{res!.rows.slice(0, 60).map((r: Json) => (
                    <tr key={r.TransactionID}><td className="mono">{r.TransactionID}</td><td className="r">{fmt.pct(r.prob, 2)}</td><td>{r.band}</td><td>{r.conformal_set}</td><td className="r">{r.n_unknown_tokens}</td></tr>
                  ))}</tbody>
                </table>
              </div>
            </>
          ) : <div className="empty">The highest-risk rows, risk bands and data-quality warnings appear here.</div>}
        </div>
      </div>
    </section>
  )
}
