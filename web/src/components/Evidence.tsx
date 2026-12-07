import { useMemo, useState } from 'react'
import { api, fmt, type Json } from '../lib/api'
import { useAsync } from '../lib/ui'
import { CIForest, DeltaBars, LineChart, Reliability } from './charts'
import Galaxy from './Galaxy'
import RankingStory from './RankingStory'

const VARIANT_NAMES: Record<string, string> = {
  V0: 'V0: embeddings → MLP, no attention', V0_v2: 'V0 on the V2 inputs', V0_v3: 'V0 on the V3 inputs',
  V1: 'V1: TabTransformer, as in the paper', V2: 'V2: + numeric bucket tokens', V3: 'V3: + past-only velocity',
  V4: 'V4: + self-supervised pretraining', 'B0 constant': 'B0: always the base rate', 'B1 random': 'B1: random scores',
}

const SOURCE_NAMES: Record<string, [string, string]> = {
  ieee: ['IEEE-CIS', 'real card-not-present transactions'], synth: ['FraudLens-Synth', 'simulated, same schema'],
}

export default function Evidence({ meta }: { meta: Json | null }) {
  const srcs: Json[] = meta?.sources ?? []
  const [picked, setPicked] = useState<string | null>(null)
  const k: string = picked ?? srcs.find((x) => x.source === 'ieee')?.key ?? srcs[0]?.key ?? ''
  const cur = srcs.find((x) => x.key === k)
  const rowLevel = cur ? cur.row_level : true
  const res = useAsync(() => api.results(k), [k])
  const galaxy = useAsync(() => (rowLevel ? api.web('galaxy.json') : Promise.reject(new Error('rows withheld'))), [rowLevel])
  const training = useAsync(() => api.web('training.json', k), [k])
  const importance = useAsync(() => api.web('importance.json', k), [k])
  const runs = useAsync(() => api.runs(k), [k])
  const r = res.data as Json | undefined
  const rowSource = srcs.find((x) => x.row_level)

  return (
    <section className="exhibit" id="evidence" aria-labelledby="evidence-title">
      <div className="exhibit-head">
        <h2 id="evidence-title">The evidence, in the order a sceptic would ask for it</h2>
        <p>Does it rank fraud above legitimate payments? Does the transformer part matter? Could the score come from
          leakage or luck? Every figure below is read from the evaluation output; none of the numbers are typed in by hand.</p>
      </div>

      {srcs.length > 1 && (
        <div className="source-switch" role="group" aria-label="Which data the evidence comes from">
          {srcs.map((x) => {
            const [name, what] = SOURCE_NAMES[x.source] ?? [x.source, '']
            return (
              <button key={x.key} aria-pressed={x.key === k} onClick={() => setPicked(x.key)}>
                <span className="src-name">{name}</span>
                <span className="src-what">{what}{x.test_rows ? `, ${fmt.int(x.test_rows)} sealed test rows` : ''}</span>
              </button>
            )
          })}
        </div>
      )}

      {rowLevel ? <RankingStory /> : (
        <p className="sidenote spaced" style={{ maxWidth: '62ch' }}>
          <strong>Two views are missing here on purpose.</strong> The ranking story and the embedding galaxy plot
          individual transactions, and the IEEE-CIS terms do not allow its rows to be republished. They are shown for
          the simulator{rowSource ? <> (<button className="linkish" onClick={() => setPicked(rowSource.key)}>switch to it</button>)</> : null}.
          Everything else below is an aggregate of the sealed test.
        </p>
      )}

      {res.error && <p className="empty spaced">No sealed-test results yet. Run <span className="mono">make evaluate</span>, then reload. ({res.error})</p>}
      {res.loading && !r && <p className="faint spaced">Loading results…</p>}
      {r && <Results key={k} r={r} meta={meta} />}

      {rowLevel && galaxy.data && (
        <div className="spaced">
          <h3 className="sub">Same email domain, different meaning</h3>
          <p className="sub-note">This is the paper's central idea, shown directly: contextual embeddings. Pick a domain to light up its rows. Drag either cloud to rotate it.</p>
          <Galaxy data={galaxy.data as Json} />
        </div>
      )}

      {r && <Robustness r={r} />}

      <div className="spaced grid g-2">
        {importance.data && (
          <div className="block">
            <h3 className="sub">Which fields the model leans on, globally</h3>
            <p className="sub-note">Δ validation PR-AUC when each token is blanked for every row, top 14. Larger means it matters more.</p>
            <DeltaBars rows={(importance.data as Json).tokens.slice(0, 14).map((t: Json) => ({ feature: t.token, delta: t.delta_pr_auc }))} unit="PR-AUC" />
          </div>
        )}
        {training.data && <Training t={training.data as Json} />}
      </div>

      {runs.data && (runs.data as Json[]).length > 0 && (
        <details className="spaced">
          <summary style={{ cursor: 'pointer', fontWeight: 600 }}>Every training run, {(runs.data as Json[]).length} in total, including the ones that lost</summary>
          <div style={{ overflowX: 'auto', marginTop: '1rem' }}>
            <table className="data">
              <thead><tr><th>run</th><th>variant</th><th className="r">seed</th><th className="r">d</th><th className="r">layers</th><th className="r">heads</th><th className="r">lr</th><th className="r">pos_weight</th><th className="r">labels</th><th className="r">val PR-AUC</th><th className="r">best epoch</th><th className="r">params</th><th className="r">seconds</th></tr></thead>
              <tbody>
                {(runs.data as Json[]).map((x) => (
                  <tr key={x.run_id} className={x.run_id === r?.selected?.run_id ? 'hl' : ''}>
                    <td className="mono">{x.run_id}</td><td>{x.variant}</td><td className="r">{x.seed}</td><td className="r">{x.d}</td><td className="r">{x.layers}</td>
                    <td className="r">{x.heads}</td><td className="r">{x.lr}</td><td className="r">{x.pos_weight}</td><td className="r">{fmt.pct(x.label_fraction, 0)}</td>
                    <td className="r">{fmt.p(x.val_pr_auc, 4)}</td><td className="r">{x.best_epoch}</td><td className="r">{fmt.int(x.params)}</td><td className="r">{fmt.int(x.train_seconds)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </section>
  )
}

function Results({ r, meta }: { r: Json; meta: Json | null }) {
  const m = r.main
  const t = m.at_t_f1
  const synth = r.source === 'synth'
  const comp = r.comparison as Json
  const ablRows = useMemo(() => {
    const rows: Json[] = []
    for (const v of ['V1', 'V2', 'V3', 'V4']) {
      const d = comp[v]?.delta_vs_partner
      if (!d) continue
      const ds = d.per_seed.map((s: Json) => s.delta as number)
      const lo = Math.min(...ds), hi = Math.max(...ds)
      const nPos = ds.filter((x: number) => x > 0).length
      rows.push({ label: `${v} − ${d.partner.replace('_', ' on ')}`, value: d.mean_delta, lo, hi, tone: v === r.selected.variant ? 'uv' : 'ink',
        note: `mean of ${ds.length} matched-seed pairs; whisker = lowest to highest pair; ${nPos} of ${ds.length} pairs favour attention` })
    }
    return rows
  }, [comp, r.selected.variant])
  const slices = (r.slices as Json[]).filter((s) => s.pr_auc_ci)
  const seenS = slices.find((s) => s.slice.startsWith('uid seen')), unseenS = slices.find((s) => s.slice.startsWith('uid unseen'))
  const uidNote = seenS && unseenS
    ? `Accounts never seen in training score ${fmt.p(unseenS.pr_auc, 2)} against ${fmt.p(seenS.pr_auc, 2)} for known accounts, but fraud is ${fmt.pct(unseenS.prevalence, 1)} of new-account rows and ${fmt.pct(seenS.prevalence, 1)} of the rest${r.source === 'synth' ? ' (in the simulator, rings and synthetic identities arrive on fresh accounts)' : ''}.`
    : ''
  const cf = m.conformal['0.10']
  const conformalNote = cf && cf.coverage_fraud < cf.target - 0.02
    ? `At α = 0.10 fraud coverage fell short on the sealed test: ${fmt.pct(cf.coverage_fraud, 1)} against the ${fmt.pct(cf.target, 0)} target. The cut-offs were set on the validation period${r.source === 'synth' ? ', which contained a card-testing wave, so its frauds look unlike the test period\'s' : ', and the test period\'s frauds score differently from the validation period\'s'}, so the exchangeability assumption fails. Reported, not tuned away.`
    : cf ? `At α = 0.10 coverage held on the sealed test: ${fmt.pct(cf.coverage_fraud, 1)} of frauds and ${fmt.pct(cf.coverage_legit, 1)} of legitimate rows.` : ''
  const le = r.label_efficiency as Json[]
  const leSeries = useMemo(() => {
    if (!le?.length) return null
    const agg = (pre: boolean) => {
      const by = new Map<number, number[]>()
      le.filter((x) => x.pretrained === pre).forEach((x) => by.set(x.fraction, [...(by.get(x.fraction) ?? []), x.test_pr_auc]))
      return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([f, v]) => {
        const mean = v.reduce((a, b) => a + b, 0) / v.length
        const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, v.length - 1))
        return { x: f * 100, y: mean, lo: mean - sd, hi: mean + sd }
      })
    }
    return [{ name: 'RTD-pretrained', color: 'var(--ink)', points: agg(true) }, { name: 'from scratch', color: 'var(--partner)', points: agg(false), hollow: true }]
  }, [le])

  return (
    <>
      <div className="spaced" style={{ maxWidth: '62rem' }}>
        <p style={{ fontFamily: 'var(--display)', fontSize: 'clamp(1.6rem, 2.6vw, 2.25rem)', lineHeight: 1.25, fontVariationSettings: "'opsz' 40", maxWidth: '34ch' }} className="num">
          On {fmt.int(r.data.test.rows)} sealed transactions it was never tuned on, the selected model reaches a <span style={{ whiteSpace: 'nowrap' }}>PR-AUC</span> of{' '}
          <span style={{ whiteSpace: 'nowrap' }}>{fmt.p(m.pr_auc)}</span> (95% CI {fmt.p(m.pr_auc_ci.lo)} to {fmt.p(m.pr_auc_ci.hi)}).
          Always answering "legitimate" would score {fmt.p(m.prevalence)}.
        </p>
        <p className="muted">
          Variant {r.selected.variant}, run <span className="mono">{r.selected.run_id}</span>, pre-registered and then scored once.
          {synth && <> <b style={{ color: 'var(--gold)' }}>The data is FraudLens-Synth</b>, a simulator with the IEEE-CIS schema, so these numbers show the pipeline works but say nothing yet about real-world fraud.</>}
          {r.source === 'ieee' && <> <b>The data is IEEE-CIS</b>: real card-not-present payments from the 2019 Kaggle competition, split by time.
            Its rows may not be republished, so everything here is an aggregate of the sealed test.</>}
        </p>
      </div>

      <div className="spaced grid g-main-side">
        <div className="block">
          <table className="data">
            <thead><tr><th>Sealed test, one pre-registered run</th><th className="r">Value</th><th className="r">95% interval</th></tr></thead>
            <tbody>
              <tr><td>PR-AUC (average precision), primary</td><td className="r">{fmt.p(m.pr_auc, 4)}</td><td className="r">{fmt.p(m.pr_auc_ci.lo, 4)} to {fmt.p(m.pr_auc_ci.hi, 4)}</td></tr>
              <tr><td>PR-AUC, resampling whole days</td><td className="r"></td><td className="r">{fmt.p(m.pr_auc_ci_day_block.lo, 4)} to {fmt.p(m.pr_auc_ci_day_block.hi, 4)}</td></tr>
              <tr><td>ROC-AUC</td><td className="r">{fmt.p(m.roc_auc, 4)}</td><td className="r">{fmt.p(m.roc_auc_ci.lo, 4)} to {fmt.p(m.roc_auc_ci.hi, 4)}</td></tr>
              <tr><td>Precision at the val-chosen threshold ({fmt.pct(t.threshold, 1)})</td><td className="r">{fmt.pct(t.precision)}</td><td></td></tr>
              <tr><td>Recall at that threshold</td><td className="r">{fmt.pct(t.recall)}</td><td></td></tr>
              <tr><td>Recall if analysts review the top 1% / 2% / 5%</td><td className="r">{fmt.pct(m.budget_1.recall, 0)} / {fmt.pct(m.budget_2.recall, 0)} / {fmt.pct(m.budget_5.recall, 0)}</td><td></td></tr>
              <tr><td>Brier score / expected calibration error</td><td className="r">{fmt.p(m.brier, 4)} / {fmt.p(m.ece, 4)}</td><td></td></tr>
              <tr><td>Accuracy, shown only to explain why it is not used</td><td className="r">{fmt.pct(t.accuracy)}</td><td className="r faint">always legit: {fmt.pct(m.always_legit_accuracy)}</td></tr>
            </tbody>
          </table>
        </div>
        <aside className="block">
          <h3 className="sub">Confusion matrix at the threshold</h3>
          <table className="data" style={{ maxWidth: '22rem' }}>
            <thead><tr><th></th><th className="r">flagged</th><th className="r">passed</th></tr></thead>
            <tbody>
              <tr><td style={{ color: 'var(--fraud)', fontWeight: 600 }}>fraud</td><td className="r">{fmt.int(t.tp)}</td><td className="r">{fmt.int(t.fn)}</td></tr>
              <tr><td style={{ color: 'var(--legit)', fontWeight: 600 }}>legitimate</td><td className="r">{fmt.int(t.fp)}</td><td className="r">{fmt.int(t.tn)}</td></tr>
            </tbody>
          </table>
          <p className="sidenote" style={{ marginTop: '1rem' }}>The threshold, calibrator and alert budgets were all fixed on validation data and
            committed in <a href="#prereg">the pre-registration</a> before this table existed.</p>
        </aside>
      </div>

      <div className="spaced grid g-2">
        <figure className="figure block">
          <h3 className="sub">Precision–recall</h3>
          <LineChart xLabel="Recall" yLabel="Precision" xDomain={[0, 1]} yDomain={[0, 1]}
            series={[{ name: r.selected.variant, color: 'var(--ink)', points: m.curves.pr.map((p: Json) => ({ x: p.recall, y: p.precision })) }]}
            refLines={[{ y: m.prevalence, label: `random ranking = prevalence ${fmt.pct(m.prevalence, 1)}` }]} xFmt={(v) => fmt.pct(v, 0)} yFmt={(v) => fmt.pct(v, 0)} />
        </figure>
        <figure className="figure block">
          <h3 className="sub">Calibration</h3>
          <Reliability bins={m.reliability} />
          <figcaption>Twelve equal-count bins. A point on the dotted line means "when it says 10%, about 10% are fraud".</figcaption>
        </figure>
      </div>

      <div className="spaced">
        <h3 className="sub">Does the transformer matter?</h3>
        <p className="sub-note">Each variant is compared with an identical model whose attention layers are deleted: same embeddings, head,
          data and seeds. Each dot is the mean Δ PR-AUC on the sealed test over five matched seed pairs, and the whisker runs from the
          lowest to the highest pair. If it crossed zero, some seeds would disagree, and that would be reported too.</p>
        <div className="grid g-main-side">
          <CIForest rows={ablRows} xLabel="Δ PR-AUC vs the same model without attention" zero={0} fmtV={(v) => fmt.signed(v, 4)} />
          <p className="sidenote">
            <strong>Selected model: Δ {fmt.signed(r.ablation.delta, 4)}</strong> (95% CI {fmt.signed(r.ablation.lo, 4)} to {fmt.signed(r.ablation.hi, 4)}),
            ROC-AUC Δ {fmt.signed(r.ablation.roc.delta, 4)}.{' '}
            {r.ablation.lo > 0 ? 'The interval excludes zero, so attention adds measurable ranking quality on this data.'
              : r.ablation.hi < 0 ? 'The interval is below zero: removing attention helped on this data. That is reported as a finding.'
                : 'The interval includes zero: on this data we cannot claim attention helps. That is reported as a finding, not hidden.'}
          </p>
        </div>
        <table className="data spaced" style={{ marginTop: '1.6rem' }}>
          <thead><tr><th>Model</th><th className="r">val PR-AUC (5 seeds)</th><th className="r">test PR-AUC ± sd</th><th className="r">test ROC-AUC</th><th className="r">recall at 2%</th></tr></thead>
          <tbody>
            {Object.entries(comp).map(([k, v]: [string, any]) => (
              <tr key={k} className={k === r.selected.variant ? 'hl' : ''}>
                <td>{VARIANT_NAMES[k] ?? k}</td>
                <td className="r">{v.val_pr_auc_mean != null ? fmt.p(v.val_pr_auc_mean, 4) : '—'}</td>
                <td className="r">{fmt.p(v.pr_auc, 4)}{v.pr_auc_std != null ? ` ± ${fmt.p(v.pr_auc_std, 4)}` : ''}</td>
                <td className="r">{fmt.p(v.roc_auc, 4)}</td>
                <td className="r">{fmt.pct(v.recall_2, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="spaced grid g-main-side" id="prereg">
        <div className="block">
          <h3 className="sub">Could it be leakage, or luck?</h3>
          <table className="data">
            <thead><tr><th>Check</th><th>What should happen</th><th className="r">Result</th><th></th></tr></thead>
            <tbody>
              <tr><td>S1: train on shuffled labels</td><td>collapse to the base rate</td><td className="r">PR-AUC {fmt.p(r.sanity.S1.pr_auc, 4)} vs {fmt.p(r.sanity.S1.prevalence, 4)}</td><td>{r.sanity.S1.pass ? <span className="pass">✓ pass</span> : <span className="fail">✗ fail</span>}</td></tr>
              <tr><td>S2: TransactionID only</td><td>near chance, so row order does not leak the label</td><td className="r">ROC-AUC {fmt.p(r.sanity.S2.roc_auc, 4)}</td><td>{r.sanity.S2.pass ? <span className="pass">✓ pass</span> : <span className="fail">✗ see note</span>}</td></tr>
              <tr><td>S3: TransactionDT only</td><td>documents drift over time</td><td className="r">ROC-AUC {fmt.p(r.sanity.S3.roc_auc, 4)}</td><td className="faint">reported</td></tr>
              <tr><td>S4: preprocessor refit</td><td>transforming test changes nothing</td><td className="r">{r.sanity.S4.identical_transform ? 'identical' : 'differs'}</td><td>{r.sanity.S4.pass ? <span className="pass">✓ pass</span> : <span className="fail">✗ fail</span>}</td></tr>
              <tr><td>S5: app equals offline</td><td>web scores = report scores</td><td className="r">pytest</td><td className="faint">in CI</td></tr>
            </tbody>
          </table>
          {!r.sanity.S1.pass && r.source === 'ieee' && (
            <p className="sidenote" style={{ marginTop: '1rem' }}>
              <strong>S1 failed, and the cause is in the check, not the data.</strong> Across its six epochs the shuffled-label
              model's validation ROC-AUC swung from 0.71 to 0.40: its output is an arbitrary direction through the data,
              and on IEEE-CIS almost any direction correlates with fraud, with one sign or the other. Early stopping picked
              the epoch by validation PR-AUC on the true labels, so it kept a favourable sign. No label reaches training.
              The check should use a fixed final epoch; that change comes after this pre-registered run, not inside it.
            </p>
          )}
          <p className="sub-note" style={{ marginTop: '1rem' }}>
            The split is chronological: train on the past, validate on the next 15%, test on the last 15%. Labels for the
            test rows live in a separate file that only the evaluation script and the reveal endpoint may open, and a unit test scans the code to enforce it.
          </p>
        </div>
        <aside className="block">
          <h3 className="sub">Pre-registration</h3>
          {(r.preregistration ?? meta?.preregistration) ? (
            <>
              <p className="sub-note">Before the sealed test was scored, these hashes were committed to git. If the model or the test file had
                changed afterwards, the hashes would not match.</p>
              <PreregHashes text={r.preregistration ?? meta!.preregistration} />
            </>
          ) : <p className="empty">Not yet pre-registered.</p>}
        </aside>
      </div>

      <div className="spaced grid g-2">
        <div className="block">
          <h3 className="sub">Where it is weaker</h3>
          <p className="sub-note">PR-AUC by slice of the sealed test. Compare slices with care: a random ranking scores the slice's own fraud
            rate, so a slice with more fraud starts from a higher floor. {uidNote}</p>
          <CIForest rows={slices.map((s) => ({ label: `${s.slice} (${fmt.int(s.fraud)} fraud)`, value: s.pr_auc, lo: s.pr_auc_ci.lo, hi: s.pr_auc_ci.hi,
            tone: s.slice.startsWith('uid unseen') ? 'uv' : 'ink', note: `n = ${fmt.int(s.n)}, prevalence ${fmt.pct(s.prevalence, 1)}` }))} xLabel="PR-AUC (95% bootstrap CI)" domain={[0, 1]} />
        </div>
        <div className="block">
          {leSeries && (
            <>
              <h3 className="sub">When labels are scarce</h3>
              <p className="sub-note">Labels arrive slowly in fraud, through chargebacks. The encoder is pretrained without labels (replaced-token detection on
                train plus the unlabelled pool), then fine-tuned on a fraction of the labels. Test PR-AUC, mean ± sd over 3 seeds.</p>
              <LineChart series={leSeries} xLabel="Labelled share of the training set (%)" yLabel="Test PR-AUC" xLog xDomain={[1, 100]} height={280}
                yDomain={[Math.min(...leSeries.flatMap((s) => s.points.map((p) => p.lo))) - 0.01, Math.max(...leSeries.flatMap((s) => s.points.map((p) => p.hi))) + 0.01]}
                xFmt={(v) => `${v}%`} yFmt={(v) => fmt.p(v, 2)} />
            </>
          )}
          <h3 className="sub" style={{ marginTop: '2rem' }}>Conformal prediction sets</h3>
          <p className="sub-note">Instead of one score, the model returns every label it cannot rule out at a chosen error rate. If both labels
            remain possible, or neither is typical, the row goes to a human. The guarantee assumes the future looks like validation, so
            coverage is measured on the later, sealed test rather than assumed.</p>
          <table className="data">
            <thead><tr><th>Error rate α</th><th className="r">target</th><th className="r">fraud covered</th><th className="r">legit covered</th>
              <th className="r">both possible</th><th className="r">neither typical</th></tr></thead>
            <tbody>
              {Object.entries(m.conformal).map(([a, c]: [string, any]) => (
                <tr key={a}><td>{a}</td><td className="r">{fmt.pct(c.target, 0)}</td>
                  <td className="r" style={{ color: c.coverage_fraud >= c.target - 0.02 ? undefined : 'var(--fraud)' }}>{fmt.pct(c.coverage_fraud, 1)}</td>
                  <td className="r" style={{ color: c.coverage_legit >= c.target - 0.02 ? undefined : 'var(--fraud)' }}>{fmt.pct(c.coverage_legit, 1)}</td>
                  <td className="r">{fmt.pct(c.share_uncertain, 1)}</td><td className="r">{fmt.pct(c.share_empty, 1)}</td></tr>
              ))}
            </tbody>
          </table>
          {conformalNote && <p className="sidenote" style={{ marginTop: '1rem' }}>{conformalNote}</p>}
        </div>
      </div>
    </>
  )
}

function PreregHashes({ text }: { text: string }) {
  const rows = text.split('\n').filter((l) => /SHA-256|Git commit|Date \(UTC\)|Selected run_id/.test(l))
    .map((l) => l.split('|').map((c) => c.trim()).filter(Boolean)).filter((c) => c.length >= 2)
  return (
    <dl style={{ margin: 0, display: 'grid', gap: '0.55rem' }}>
      {rows.map(([k, v]) => (
        <div key={k}><dt className="faint" style={{ fontSize: 'var(--t-xs)' }}>{k}</dt>
          <dd className="mono" style={{ margin: 0, fontSize: 'var(--t-xs)', wordBreak: 'break-all', color: 'var(--uv)' }}>{v.replace(/`/g, '')}</dd></div>
      ))}
    </dl>
  )
}

function Robustness({ r }: { r: Json }) {
  const rb = r.robustness as Json[]
  const mk = (mode: string) => ['selected', 'transformer removed'].map((mdl) => ({
    name: mdl === 'selected' ? 'with attention' : 'without attention', color: mdl === 'selected' ? 'var(--ink)' : 'var(--partner)', hollow: mdl !== 'selected',
    points: rb.filter((x) => x.mode === mode && x.model === mdl).map((x) => ({ x: x.k * 100, y: x.pr_auc, lo: x.pr_auc - x.pr_auc_std, hi: x.pr_auc + x.pr_auc_std })),
  }))
  const all = rb.map((x) => x.pr_auc)
  const at = (mode: string, mdl: string, k: number) => rb.find((x) => x.mode === mode && x.model === mdl && Math.abs(x.k - k) < 1e-9)?.pr_auc
  const kMax = Math.max(...rb.map((x) => x.k))
  const drop = (mode: string, mdl: string) => (at(mode, mdl, 0) ?? 0) - (at(mode, mdl, kMax) ?? 0)
  const verdict = (mode: string, word: string) => {
    const a = drop(mode, 'selected'), b = drop(mode, 'transformer removed')
    return `${word} ${Math.round(kMax * 100)}% of tokens, PR-AUC falls by ${fmt.p(a, 3)} with attention and by ${fmt.p(b, 3)} without`
  }
  const worse = drop('noisy', 'selected') > drop('noisy', 'transformer removed')
  const yd: [number, number] = [Math.max(0, Math.min(...all) - 0.05), Math.min(1, Math.max(...all) + 0.03)]
  return (
    <div className="spaced">
      <h3 className="sub">Robust to missing and noisy fields?</h3>
      <p className="sub-note">The paper claims contextual embeddings degrade gracefully. On the sealed test, a share of every row's categorical tokens is blanked
        (left) or swapped for a random real value from another row (right). Mean of 3 random masks each.
        {' '}{verdict('missing', 'Blanking')}; {verdict('noisy', 'replacing')}.
        {worse ? ' On this data the claim does not hold for noise: the attention model starts higher but degrades faster, because a wrong token is passed on to every other field it attends to.'
          : ' On this data the attention model degrades no faster than the ablation.'}</p>
      <div className="grid g-2">
        <LineChart series={mk('missing')} xLabel="Tokens set to missing (%)" yLabel="Test PR-AUC" yDomain={yd} height={260} yFmt={(v) => fmt.p(v, 2)} />
        <LineChart series={mk('noisy')} xLabel="Tokens replaced with noise (%)" yLabel="Test PR-AUC" yDomain={yd} height={260} yFmt={(v) => fmt.p(v, 2)} />
      </div>
    </div>
  )
}

function Training({ t }: { t: Json }) {
  const series = ['selected', 'transformer removed'].filter((k) => t[k]).map((k) => ({
    name: k === 'selected' ? 'with attention' : 'without attention', color: k === 'selected' ? 'var(--ink)' : 'var(--partner)', hollow: k !== 'selected',
    points: (t[k] as Json[]).map((e) => ({ x: e.epoch, y: e.val_pr_auc })),
  }))
  return (
    <div className="block">
      <h3 className="sub">Training, epoch by epoch</h3>
      <p className="sub-note">Validation PR-AUC per epoch. Early stopping keeps the best epoch and stops after four epochs without improvement.</p>
      <LineChart series={series} xLabel="Epoch" yLabel="Validation PR-AUC" height={260} yFmt={(v) => fmt.p(v, 3)}
        yDomain={[Math.min(...series.flatMap((s) => s.points.map((p) => p.y))) - 0.01, Math.max(...series.flatMap((s) => s.points.map((p) => p.y))) + 0.005]} />
    </div>
  )
}
