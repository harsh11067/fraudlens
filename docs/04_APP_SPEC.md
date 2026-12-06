# 04 — FraudLens App Specification

**What it is:** a local Streamlit research workbench. It loads one saved model run and makes the evaluation visible and checkable live.
**What it is not:** a bank's fraud system. It never connects to accounts, asks for credentials, or blocks payments. A banner on every page says so.

---

## 0. Architecture

```
            ┌──────────────── src/fraudlens/predict.py (ONE inference path) ───────────────┐
CSV / rows ─► schema check ─► preprocessor.transform ─► TabTransformer ─► calibrator ─► bands │
            └──────────────────────────────────────────────────────────────────────────────┘
                 ▲ used by app pages            ▲ used by evaluation/evaluate.py
answer_key.parquet ──► challenge/reveal.py only (never imported by predict.py)
```

- The app loads `artifacts/models/<run_id>/` once (`st.cache_resource`) and never retrains, except on the optional Live Retrain page, which writes to a separate scratch directory.
- `predict.score(df) -> DataFrame[TransactionID, raw_prob, prob, decision, band, n_unknown_tokens, warnings]`.
- Device: CPU is fine for inference; batch 4,096 rows.

---

## 1. Page: Home / Overview (model card)
- Active model: run_id, variant, git commit, training date, data split hashes, param count.
- Headline sealed-test metrics **read from `reports/results.md` artifacts (json)**, never hardcoded, with CIs.
- Current-session stats: rows scored, by risk band, challenge score so far.
- Disclaimer banner (research prototype; probabilities are model estimates, not accusations).

## 2. Page: Score CSV
**Input contract:** a CSV in IEEE-CIS format (transaction columns, optionally identity columns, optionally `isFraud`).

Steps:
1. Upload → read with dtype hints → show row/column counts and a 20-row preview.
2. **Schema validation:**
   - Required: every column in the saved feature order (identity columns may be absent → treated as missing, flagged).
   - Rejected with reason: wrong dtypes that can't be coerced, `TransactionAmt` ≤ 0 or NaN, duplicate `TransactionID`.
   - Extra columns: ignored and listed.
   - `isFraud` present: **removed before scoring**, kept aside for the evaluation panel. A visible note says "labels were detected and withheld from the model".
3. Score → table sorted by probability, with filters by band.
4. Data-quality panel: per-row unknown-category count, top unseen categories, % missing identity.
5. If labels were supplied: metrics panel (PR-AUC with CI, confusion matrix at `t_f1`, recall@budgets) with a sample-size warning when fraud count < 30.
6. Export: scored CSV (`TransactionID, prob, band, decision, model_run_id`).

**No silent column mapping.** If a file doesn't match the schema, show exactly which columns are missing. Arbitrary bank-statement CSVs are rejected with an explanation (the model needs IEEE-CIS features).

## 3. Page: Verification Challenge (centrepiece)
Pool = sealed test set (`test_X.parquet`). Labels live only in `answer_key.parquet`, read by `reveal.py`.

### 3a. Single-transaction mode
1. The professor enters a **seed** (or presses "random").
2. The app samples one TransactionID. Option: "draw from fraud-enriched pool" (50/50) so fraud cases actually appear.
3. Show the features (readable ones first: amount, ProductCD, card4/6, email domains, device, hour).
4. **Predict → commit:** append to `challenge_log.jsonl`:
   `{ts_utc, seed, TransactionID, prob, decision, run_id, commit_hash = sha256(TransactionID|prob|decision|ts|session_salt)}`.
   Show the prediction and the commit hash on screen.
5. **Reveal** (button enabled only after commit): `reveal.py` reads the label → correct / incorrect, with a running session confusion matrix.
6. Session log downloadable. Anyone can recompute the hashes to confirm predictions weren't edited after the reveal.

### 3b. Batch mode
- Professor's seed + n (default 2,000) + sampling ∈ {random, stratified at true prevalence, fraud-enriched}.
- Predict all → commit a single hash of the predictions file → reveal → full metrics with bootstrap CI.
- Side-by-side: **live batch metrics vs offline report metrics**. They should agree within the CI. This is the strongest live consistency proof.
- Inline note: "With random sampling, n = 100 contains only ~3–4 frauds, so recall can swing between 0% and 100% by chance. Use n ≥ 2,000 or stratified sampling for meaningful numbers."

### 3c. Blind-file mode (professor holds the answers)
1. The app exports `challenge_rows.csv` (features only) and `answer_key_<seed>.csv` separately. The professor keeps the key (USB/email).
2. Score `challenge_rows.csv` on the Score CSV page → export predictions.
3. The professor scores the predictions against their own key (spreadsheet or the included `score_predictions.py`). The presenter never touches the labels.

## 4. Page: Investigate & What-if
**Investigate** (a real transaction from a scored set or the test pool):
- Probability, band, and the features.
- Occlusion importance: top-10 columns by Δ probability when set to missing/median. This is the primary explanation.
- Attention heatmap (layer/head selectable) with the caveat text: "Attention shows where the model looked, not why it decided."
- If the row is from the test pool and has already been revealed in the challenge, show the true label; otherwise don't.

**What-if** (on a copy of a real row):
- Editable readable fields: `TransactionAmt` (slider, log scale), `ProductCD`, `card4`, `card6`, `P_emaildomain`, `R_emaildomain`, `DeviceType`, `DeviceInfo` family, hour. All other features keep the source row's real values, so every model input is valid.
- Live probability with a delta vs the original row.
- Persistent label: **"HYPOTHETICAL — no ground-truth label exists for an edited transaction; this shows model behaviour, not accuracy."**
- 1-D sweep chart: probability vs amount (or hour) holding everything else fixed.

## 5. Page: Model Lab
All figures load from saved json/png produced by the evaluation scripts. Nothing is computed with hand-entered numbers.
- Architecture diagram + param count + config.
- Training curves (loss, val PR-AUC) for the selected run.
- Results tables from `results.md` (main, comparison, sanity, slices).
- PR curve and ROC curve with baselines drawn; reliability diagram.
- V0 vs selected model paired-bootstrap Δ with CI.
- Robustness curve; label-efficiency curve (if Stretch A is done).
- Embedding map (exploratory).
- Kaggle score screenshot.
- Dataset card: source, terms, label definition, account-level label caveat, limitations.

## 6. Page (optional): Live Retrain
Proves the pipeline really trains, rather than shipping a fixed file.
- Inputs: seed, train subsample size (default 100k rows, chronological prefix of train), epochs (default 3), variant (V0/V2).
- Trains from scratch on CPU/GPU in a background thread; streams loss and val PR-AUC.
- Outputs a val PR-AUC. Expected to be **lower** than the full model (less data, fewer epochs) — say so up front.
- Two seeds → two slightly different results in the same range. That variation is itself evidence of real training.
- Scratch artifacts are never used by other pages.

## 7. Stretch B toggle
If the India model exists: a model selector in the sidebar (`IEEE-CIS` / `India-synthetic`) with separate schemas. Every page shows a "synthetic data" badge when India is active.

---

## 8. QA tests (`tests/`)

| Test | Asserts |
|---|---|
| `test_no_label_leak.py` | `predict.py` / preprocess raise if `isFraud` is in inputs; `answer_key` path referenced only in `evaluate.py`, `reveal.py`, tests |
| `test_app_matches_offline.py` | `predict.score(test_X)` equals saved offline test predictions (max abs diff ≤ 1e-6) |
| `test_schema.py` | Missing column → clear error listing columns; extra columns ignored; non-numeric amount rejected |
| `test_unknown_categories.py` | Unseen category values → `<UNK>`, counted, no crash |
| `test_identity_absent.py` | CSV without identity columns scores, with a `has_identity=0` warning |
| `test_velocity_past_only.py` | Appending future rows doesn't change past rows' velocity features |
| `test_commit_reveal.py` | Reveal impossible before commit; hash recomputes from the log |
| `test_determinism.py` | Same input twice → identical scores (eval mode, no dropout) |
| `test_empty_and_huge.py` | Empty CSV handled; 200k-row CSV scores in batches without OOM |

## 9. Privacy and responsible use
- No credentials, OTPs, PINs or account access, ever.
- IEEE-CIS data is anonymised. Still, don't publish row-level data or screenshots with full card fields beyond what's needed.
- Uploaded files are processed in memory and not persisted unless exported by the user.
- Model scores are prompts for human review, never accusations.
