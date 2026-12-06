import { useRef, useState } from 'react'
import { fmt, type Json } from '../lib/api'
import { LineChart } from './charts'

export default function Retrain(_: { meta: Json | null }) {
  const [seed, setSeed] = useState(7)
  const [rows, setRows] = useState(100000)
  const [epochs, setEpochs] = useState(3)
  const [variant, setVariant] = useState('V2')
  const [runs, setRuns] = useState<{ seed: number; variant: string; epochs: Json[]; done?: Json; error?: string }[]>([])
  const [running, setRunning] = useState(false)
  const es = useRef<EventSource | null>(null)

  function start() {
    es.current?.close()
    setRunning(true)
    const idx = runs.length
    setRuns((r) => [...r, { seed, variant, epochs: [] }])
    const src = new EventSource(`/api/retrain?seed=${seed}&rows=${rows}&epochs=${epochs}&variant=${variant}`)
    es.current = src
    src.onmessage = (e) => {
      const m = JSON.parse(e.data)
      setRuns((all) => all.map((r, i) => i !== idx ? r : m.event === 'epoch' ? { ...r, epochs: [...r.epochs, m] }
        : m.event === 'done' ? { ...r, done: m } : m.event === 'error' ? { ...r, error: m.message } : r))
      if (m.event === 'done' || m.event === 'error') { src.close(); setRunning(false) }
    }
    src.onerror = () => { src.close(); setRunning(false) }
  }

  const tones = ['var(--ink)', 'var(--partner)', 'var(--legit)', 'var(--gold)']
  const series = runs.filter((r) => r.epochs.length).map((r, i) => ({
    name: `seed ${r.seed} · ${r.variant}`, color: tones[i % tones.length], hollow: i % 2 === 1,
    points: r.epochs.map((e) => ({ x: e.epoch, y: e.val_pr_auc })),
  }))

  return (
    <section className="exhibit" id="retrain" aria-labelledby="retrain-title">
      <div className="exhibit-head">
        <h2 id="retrain-title">Retrain it from scratch, with your seed</h2>
        <p>The shipped weights are not the only proof. This trains a fresh model from random initialisation on a slice of the training data while you watch.
          It will score lower than the full model, since it gets less data and fewer epochs. Two different seeds should land close together but not identically.</p>
      </div>
      <div className="grid g-side-main">
        <div className="block" style={{ display: 'grid', gap: '1rem', alignContent: 'start' }}>
          <div className="row" style={{ alignItems: 'end' }}>
            <label className="field">Seed<input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></label>
            <label className="field">Training rows<input type="number" step={10000} min={5000} max={300000} value={rows} onChange={(e) => setRows(+e.target.value)} /></label>
            <label className="field">Epochs<input type="number" min={1} max={8} value={epochs} onChange={(e) => setEpochs(+e.target.value)} /></label>
          </div>
          <div className="field"><span>Variant</span>
            <div className="row tight">
              {['V0', 'V1', 'V2', 'V3'].map((v) => <button key={v} className="chip" aria-pressed={variant === v} onClick={() => setVariant(v)}>{v}{v === 'V0' ? ', no attention' : ''}</button>)}
            </div>
          </div>
          <div><button onClick={start} disabled={running}>{running ? 'Training…' : 'Train a new model'}</button></div>
          <p className="sidenote">Uses the first {fmt.int(rows)} transactions in time order and the same validation split as the main model.
            Weights go to a scratch folder that no other part of the app reads.</p>
          {runs.map((r, i) => (r.done || r.error) && (
            <div key={i} className="num" style={{ fontSize: 'var(--t-m)' }}>
              Seed {r.seed}, {r.variant}: {r.error ? <span className="error">{r.error}</span>
                : <>val PR-AUC <b>{fmt.p(r.done!.val_pr_auc, 4)}</b> after {r.done!.epochs_run} epochs, {r.done!.elapsed.toFixed(0)} s</>}
            </div>
          ))}
        </div>
        <div className="block">
          {series.length ? (
            <LineChart series={series} xLabel="Epoch" yLabel="Validation PR-AUC" height={300} yFmt={(v) => fmt.p(v, 3)} />
          ) : <div className="empty">Validation PR-AUC appears here after every epoch.</div>}
        </div>
      </div>
    </section>
  )
}
