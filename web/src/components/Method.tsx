import { fmt, type Json } from '../lib/api'

export default function Method({ meta }: { meta: Json | null }) {
  const man = meta?.manifest
  const synth = meta?.source === 'synth'
  const cfg = meta?.config
  return (
    <section className="exhibit" id="method" aria-labelledby="method-title">
      <div className="exhibit-head">
        <h2 id="method-title">What this is, and what it is not</h2>
        <p>A research workbench built to make one model's claims checkable. It is not a bank's fraud system: it never touches an account,
          never asks for credentials and never blocks a payment. Its scores are prompts for human review, not accusations.</p>
      </div>
      <div className="grid g-3">
        <div className="block">
          <h3 className="sub">Data</h3>
          {synth ? (
            <p>The numbers on this page come from <b>FraudLens-Synth</b>, a simulator that reproduces the IEEE-CIS structure: every named column plus V1–V114 (209 of the 434),
              the identity join, its NaN patterns and account-level label propagation, plus four fraud mechanisms (account takeover,
              card testing, device-sharing rings and bust-out). It lets the full pipeline and this demo run without redistributing Kaggle data.
              Running <span className="mono">make ieee</span> retrains everything on the real IEEE-CIS files.</p>
          ) : (
            <p>IEEE-CIS Fraud Detection (Vesta, Kaggle 2019): anonymised card-not-present payments from bank-issued cards. Labels come from chargebacks
              and are propagated to linked transactions of the same account, email or address.</p>
          )}
          {man && (
            <table className="data">
              <thead><tr><th>Split</th><th className="r">Rows</th><th className="r">Fraud</th><th className="r">Days</th></tr></thead>
              <tbody>{(['train', 'val', 'test'] as const).map((k) => (
                <tr key={k}><td>{k}</td><td className="r">{fmt.int(man[k].rows)}</td><td className="r">{fmt.pct(man[k].prevalence, 2)}</td><td className="r">{Math.round(man[k].days)}</td></tr>
              ))}</tbody>
            </table>
          )}
        </div>
        <div className="block">
          <h3 className="sub">Model</h3>
          <p>TabTransformer (Huang et al., 2020), written from scratch in PyTorch. {meta?.tokens?.length ?? '—'} categorical and bucketed-numeric
            fields become tokens with a shared column embedding. {cfg ? `${cfg.n_layers} pre-norm transformer layers (d = ${cfg.d}, ${cfg.n_heads} heads)` : 'Transformer layers'} attend
            across the fields of one transaction. {meta?.n_numeric ?? '—'} numeric features join after attention, and an MLP head outputs one logit.
            {meta?.card && <> {fmt.int(meta.card.params)} parameters, trained on an {meta.card.hardware}.</>}</p>
          <p className="muted" style={{ fontSize: 'var(--t-m)' }}>Calibrated on validation ({meta?.threshold?.calibrator?.kind ?? '—'} scaling), with the threshold set to maximise
            validation F1. Conformal sets use label-conditional split conformal on the raw logit.</p>
        </div>
        <div className="block">
          <h3 className="sub">Known limits</h3>
          <ul style={{ margin: 0, paddingLeft: '1.1rem', display: 'grid', gap: '0.45rem', fontSize: 'var(--t-m)' }}>
            <li>Most IEEE-CIS columns are anonymised, so explanations rely on the few readable fields.</li>
            <li>Labels are partly account-level, so the unseen-account slice is the honest figure.</li>
            <li>E-commerce card data is not a bank ledger. No public, labelled ledger dataset exists.</li>
            <li>No drift monitoring, chargeback feedback loop, latency target or fairness review: this is not production-ready.</li>
            <li>Attention maps show where the model looked, not why. Occlusion shows sensitivity, not cause.</li>
          </ul>
        </div>
      </div>
    </section>
  )
}
