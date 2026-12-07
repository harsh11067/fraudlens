# FraudLens

**Fraud detection on tabular card transactions with a TabTransformer, built to be checked rather than believed.**

FraudLens trains a TabTransformer (Huang et al., 2020) from scratch to rank card-not-present transactions by fraud
risk. Around the model sits a web app where anyone can challenge it live on a **sealed test set**: you draw a
transaction, make your own call, and both calls are locked with a SHA-256 commitment *before* the answer key is
opened.

**Live:** https://fraudlens-two-iota.vercel.app (challenge on FraudLens-Synth; typed-in transactions scored by the IEEE-CIS model; see *Hosting* below).

> **Data note.** The repository ships with **FraudLens-Synth**, a simulator that reproduces the structure of the
> IEEE-CIS Fraud Detection dataset (every named column plus V1–V114, the identity join, NaN patterns and account-level
> label propagation). Kaggle's terms do not allow the real rows to be redistributed. Every page and report is badged
> with its data source. `make all-ieee` reruns the whole pipeline on the real data (see below).

## Results on the real IEEE-CIS data (sealed test, one pre-registered run)

| | Sealed test (88,581 rows, 3.48% fraud) |
|---|---|
| **PR-AUC** (primary) | **0.465** (95% CI 0.446–0.482; random = 0.035) |
| ROC-AUC | 0.850 (0.841–0.858) |
| Recall when reviewing the top 1% / 2% / 5% | 24% / 38% / 54% (precision 85% / 65% / 38%) |
| Attention vs. the same model without it | Δ PR-AUC −0.0085 (−0.018 to +0.001): **not confirmed on real data** |
| Pretraining with 1% / 5% of labels | 0.260 → 0.353 / 0.314 → 0.417 PR-AUC (scratch → RTD-pretrained) |
| Shuffled-label check | **failed** (0.105 vs 0.035): caused by early stopping on true validation labels, see TECHME §22.17 |

Selected on validation: **V2**, run `search3_V2_s3`. V4 (pretrained) scored higher on test (0.497 vs 0.475, 5-seed
means), but the selection was frozen first. Full tables: [reports/ieee/results.md](reports/ieee/results.md). The site
shows these as aggregates (*Evidence → IEEE-CIS*), and the IEEE model scores what visitors type under *Write a
transaction*. The challenge uses the simulator, because IEEE-CIS rows may not be republished.

<!-- RESULTS:START -->
## Results (FraudLens-Synth, sealed test, one pre-registered run)

| | Sealed test (87,183 rows, 3.78% fraud) |
|---|---|
| **PR-AUC** (primary) | **0.831** (95% CI 0.817–0.845; random = 0.038) |
| ROC-AUC | 0.953 (0.947–0.959) |
| Precision / recall at the val-chosen threshold | 88.3% / 85.7% |
| Recall when reviewing the top 1% / 2% / 5% | 25% / 49% / 90% |
| **Attention vs. the same model without it** | Δ PR-AUC **+0.0119** (+0.0056 to +0.0190); all 20 matched seed pairs across V1–V4 favour attention |
| Pretraining with 1% of labels | 0.746 → 0.789 PR-AUC (scratch → RTD-pretrained) |
| Noise robustness (50% of tokens replaced) | 0.636 with attention vs 0.726 without: **the paper's robustness claim does not hold here** |
| Conformal coverage at α = 0.10 | fraud 82.6%, legit 89.8%: **fraud falls short of 90%** (validation had a card-testing wave) |
| Shuffled-label model | PR-AUC 0.0379 vs prevalence 0.0378: no leak |

Selected by mean validation PR-AUC: **V3** (velocity features), run `V3_s0`. V4 (pretrained) scored higher on the
test set (0.840 vs 0.836, 5-seed means), but the selection was frozen on validation before the test
was opened, so it stands. Full tables: [reports/results.md](reports/results.md) · pre-registration: [reports/preregistration.md](reports/preregistration.md).
<!-- RESULTS:END -->

## What is in here

| | |
|---|---|
| **Model** | TabTransformer written from scratch in PyTorch: shared column embeddings, a pre-norm transformer that returns its attention maps, and numeric features joined after attention. Variants: V1 = as in the paper, V2 = + quantile-bucket tokens for numerics, V3 = + past-only velocity features, V4 = + self-supervised **replaced-token-detection pretraining**. |
| **Ablation** | Every variant is paired with an identical model with the attention layers deleted (same embeddings, head, data and seeds), and compared on the sealed test with a paired bootstrap. |
| **Protocol** | Chronological 70/15/15 split. The test labels live in a separate answer-key file that only two modules may open, which a unit test enforces. The selected model, threshold and file hashes are **pre-registered in a git commit** before the single test run. |
| **Uncertainty** | Calibration (temperature / Platt / isotonic, chosen by cross-fitted Brier), alert-budget operating points, and **label-conditional conformal prediction sets** whose coverage is measured on the later test period. |
| **Checks** | Shuffled-label, ID-only and time-only models; refit-free preprocessing; app-equals-offline; slices including unseen accounts; robustness to missing and noisy fields; label efficiency. |
| **Web app** | Sealed-vault hero (87k points, three.js + GLSL), commit-and-reveal challenge with a hash-seeded guilloché seal, Merkle-committed batch test, blind mode, attention heatmaps and rollout, an engraved 3D risk terrain with counterfactual search, a scroll-driven ranking story, a contextual-embedding galaxy, live retraining over SSE, and CSV scoring with labels withheld. |

Read **[TECHME.md](TECHME.md)** for the in-depth explanation of every technique. PLAN.md and `docs/` hold the
original specifications.

## Quick start

```bash
make setup          # venv (reuses system torch if present) + npm install
make data           # simulate FraudLens-Synth and build the sealed split
make train          # experiment matrix (~2 h on an RTX 3050 laptop GPU)
make evaluate       # pre-register (git commit) -> one sealed-test run -> web export
make web            # build the front-end
make serve          # http://127.0.0.1:8000, fully offline
make test
```

### On the real IEEE-CIS data

```bash
kaggle auth login   # once, then accept the rules at https://www.kaggle.com/c/ieee-fraud-detection/rules
make all-ieee       # download, rebuild the split, retrain, re-evaluate, rebuild the site
```

The pipeline detects `data/raw/ieee/train_transaction.csv` and switches automatically. Never commit anything
under `data/`; the `.gitignore` already excludes it.

### Hosting (Vercel)

```bash
python scripts/build_deploy.py          # assembles deploy/: one FastAPI function + the front end as static files
cd deploy && npx vercel link --yes --project fraudlens
npx vercel env add FRAUDLENS_SECRET production --sensitive     # random; signs the challenge tokens
npx vercel env add VERCEL_SUPPORT_LARGE_FUNCTIONS production   # value 1: CPU torch puts the bundle near 1.2 GB
npx vercel deploy --prod
```

The hosted copy is read-only: sessions travel as signed tokens, live retraining is off, and uploads are capped at
4 MB. The script refuses to build from a non-synthetic pipeline, because the challenge shows rows one by one.

### Blind mode (for an examiner)

In the app, *Challenge → Hold the answer key yourself* downloads 500 sealed rows and their answer key as two files.
Keep the key, upload the rows under *Score a file*, export the predictions, then grade them without the server:

```bash
python scripts/score_predictions.py fraudlens_predictions.csv answer_key_seed42.csv
```

## Layout

```
src/fraudlens/
  data/           synth.py (simulator) · features.py · build_splits.py · preprocess.py
  models/         tab_transformer.py
  train.py        training, RTD pretraining, run logging
  calibrate.py    calibrators, thresholds, conformal sets
  predict.py      inference, explanations, what-if, counterfactuals
  evaluation/     metrics.py · evaluate.py (preregister | test) · export_web.py
  challenge/      commit_log.py (hash commitments, Merkle trees) · reveal.py (the only app-side label reader)
  server/app.py   FastAPI: API + built front-end
web/src/          React + three.js + GLSL front-end
scripts/          run_experiments.py · score_predictions.py
tests/            leakage, schema, app = offline, past-only features, commit/reveal, determinism
reports/          runs.csv, experiments.json, preregistration.md, results.{json,md}
```

## Limits

Most IEEE-CIS columns are anonymised, so explanations rely on the few readable fields. Labels are partly
account-level, so the unseen-account slice is the honest figure. E-commerce card data is not a bank ledger. There is
no drift monitoring, chargeback feedback loop, latency target or fairness review, so this is a research prototype,
not a production fraud system. Its scores are prompts for human review, never accusations.

## References

Huang, Khetan, Cvitkovic & Karnin (2020), *TabTransformer*, arXiv:2012.06678 · Clark et al. (2020), *ELECTRA* ·
Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction* · Jain & Wallace (2019), *Attention is
not Explanation* · Abnar & Zuidema (2020), *Quantifying Attention Flow in Transformers* · IEEE-CIS Fraud Detection (Kaggle, 2019).
