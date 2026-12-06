# FraudLens — Project Plan (v4)

**Brief from professor:** *"Fraud detection using Tab Transformer. Detect fraudulent bank transactions in tabular data using a Tab Transformer."*
**Constraint:** the detection model must be a TabTransformer. Random Forest / XGBoost are **not** used as models in this project.
**Primary dataset:** IEEE-CIS Fraud Detection (Vesta, Kaggle).
**Deliverables:** trained TabTransformer + evaluation report + FraudLens app + demo + viva readiness.

Supporting documents:

| Doc | Purpose |
|---|---|
| `docs/01_DATA_SPEC.md` | Dataset, join, chronological split, sealing, features, preprocessing, leakage rules |
| `docs/02_MODEL_SPEC.md` | TabTransformer architecture with tensor shapes, variants, training recipe, pretraining |
| `docs/03_EVALUATION_PROTOCOL.md` | Metrics, sealed-test procedure, sanity checks, error bars, Kaggle scoring, report template |
| `docs/04_APP_SPEC.md` | FraudLens pages, data contracts, Verification Challenge design, QA tests |
| `docs/05_DEMO_AND_VIVA.md` | Demo script, pre-demo checklist, fallback plan, likely professor questions with answers |

---

## 1. The project in one paragraph

We train a TabTransformer on ~590k real card transactions from IEEE-CIS. Then we prove three things with evidence: (1) it detects fraud on transactions it has never seen; (2) the transformer part matters — an identical model with attention removed does worse, or we report that it doesn't; (3) the result is not leakage or luck. Proof comes from a sealed chronological test set, shuffled-label and ID-only sanity checks, bootstrap confidence intervals, multiple seeds, and an independent score from Kaggle's hidden labels. FraudLens is the app that makes this visible live. Its centrepiece is a **Verification Challenge**: the professor picks unseen transactions, the model's prediction is locked first, and only then is the true label revealed.

---

## 2. How every phrase of the brief is covered

| Brief says | How we meet it | Evidence shown |
|---|---|---|
| "Fraud detection" | Binary classifier on `isFraud`, scored on a sealed later-in-time test set | PR-AUC, recall/precision at threshold, confusion matrix, recall at fixed alert budgets |
| "using Tab Transformer" | PyTorch implementation of Huang et al. 2020 (arXiv 2012.06678), written from scratch | Architecture diagram, code walkthrough, **ablation: same model without the transformer** |
| "bank transactions" | IEEE-CIS = payment-card transactions (bank-issued cards) processed by Vesta. *Stretch B:* a separate model on an India-centred synthetic banking dataset with account/channel fields | Dataset audit; Stretch B results, clearly labelled as synthetic |
| "tabular data" | ~430 mixed columns: categorical (card, email domain, device, M-flags) + numeric (amount, C/D/V counters) | Feature spec; attention runs over categorical + bucketed-numeric tokens |

The "bank" nuance: IEEE-CIS is e-commerce card-not-present data, not account-ledger data. Raise this ourselves (viva doc Q12) rather than have it pointed out.

---

## 3. Scope

### Core (must ship)
1. Leakage-aware data pipeline: join, chronological 70/15/15 split, **sealed test set with a separate answer key**.
2. TabTransformer and its experiment family (V0–V3, see §5).
3. Evaluation protocol: metrics, threshold chosen on validation, calibration, bootstrap CIs, 5 seeds, sanity checks, slice analysis, Kaggle late submission.
4. FraudLens app: Overview / Score CSV / Verification Challenge / Investigate & What-if / Model Lab.
5. Report, model card, demo, viva prep.

### Stretch A (strongly recommended, on-brief): self-supervised pretraining
This reproduces the paper's semi-supervised claim on new data. Pretrain the transformer with replaced-token detection on unlabeled transactions, including Kaggle's ~507k unlabeled test rows. Then fine-tune with 1 / 5 / 10 / 25 / 100% of the labels and plot the gain against no pretraining. It matches a real fraud problem: labels arrive late, through chargebacks, and are scarce.

### Stretch B (optional): India-centred banking model
A separate TabTransformer on the Mendeley "Multi-Dimensional Banking Dataset" (synthetic, CC BY 4.0). Separate schema, separate artifacts, results labelled *synthetic*. It answers the "bank transactions" wording more literally.

### Cut from v3 → moved to "Future work"
| Cut item | Why |
|---|---|
| Random Forest / XGBoost baselines | Not allowed by the brief. External reference comes from the **Kaggle leaderboard** instead (no forbidden model trained). If the professor *explicitly* asks for a tree baseline, it's a one-day add-on using the same splits. |
| Bank-statement anomaly-analysis path (Page 7) | It isn't a TabTransformer, has no labels, and can't be validated. It dilutes the "it works, here's proof" story. |
| PDF/image statement parsing | Same reason; large effort, off-brief. |
| SQLite review audit trail | Product polish with no academic value; session state is enough. |
| PaySim, 550k Kaggle "Indian banking" set | PaySim leaks via balance columns. The 550k set has unverified provenance. Neither strengthens the brief. |

---

## 4. What v4 changes vs the uploaded v3 plan

1. **Removed RF/XGBoost** (conflicts with the constraint). The comparison story is now *within* the TabTransformer family (ablations), plus trivial baselines, plus Kaggle leaderboard context.
2. **Added the transformer ablation (V0)**. Without it, nothing shows that attention contributes. This is the professor's most likely technical question.
3. **Fixed the "attention has little to attend to" risk.** Vanilla TabTransformer attends only over categorical columns, and many strong IEEE-CIS signals are numeric. V2 adds quantile-bucketed numeric tokens so attention sees them too, and stays a TabTransformer.
4. **Made entity leakage concrete.** IEEE-CIS labels propagate across a fraudulent account's linked transactions. We build an account proxy `uid` (card1 + addr1 + normalised D1) and report metrics on **unseen accounts** separately.
5. **Added sanity checks**: shuffled labels, ID-only model, time-only model.
6. **Added error bars**: bootstrap CIs, paired-bootstrap model comparisons, 5 seeds.
7. **Added calibration** (temperature or isotonic, on validation). The app shows probabilities, and with `pos_weight` training they are inflated unless calibrated.
8. **Added independent scoring** via Kaggle late submission on hidden labels.
9. **Added pre-registration**: hashes of the model and sealed test file are committed *before* the one-time test run.
10. **Verification Challenge upgraded**: commit-then-reveal logging, stratified sampling (small random samples have ~3 frauds — too noisy), batch mode whose live metrics must match the offline report within CI, and a blind-file mode where the professor holds the answer key.
11. **App reduced from 7 to 5 pages** (What-if merged into Investigate; statement analysis cut). An optional **Live Retrain** panel retrains from scratch on a subsample with the professor's seed.
12. **Single inference module** shared by the evaluation script and the app. A QA test asserts the app's scores on the test set equal the offline scores.

---

## 5. Experiment matrix

| ID | Model | Purpose |
|---|---|---|
| B0 | Constant = train prevalence | Floor. PR-AUC ≈ prevalence |
| B1 | Random scores | Floor. ROC-AUC ≈ 0.5 |
| **V0** | Embeddings → MLP (**transformer removed**) | Ablation: what attention adds |
| **V1** | TabTransformer, vanilla (categorical attention, numeric concat) | Faithful paper reproduction |
| **V2** | V1 + quantile-bucketed numeric tokens in attention | Main candidate |
| **V3** | V2 + past-only velocity features | Feature-engineering gain |
| V4 | Best of V2/V3 + RTD pretraining (Stretch A) | Semi-supervised claim |
| S1 | Best model trained on **shuffled labels** | Must collapse to B0 → no leakage |
| S2 | Model on `TransactionID` only | Must be ~chance → no ordering leak |
| S3 | Model on `TransactionDT` only | Measures time-drift signal; documents it |

All V-models: 5 seeds; choose by validation PR-AUC; **only the selected model touches the sealed test set**, once. V0 vs selected V gets a paired-bootstrap difference CI on test.

---

## 6. Phases (effort in working days; core critical path ≈ 22 days)

| Phase | Work | Days | Exit criterion |
|---|---|---|---|
| **P0 Setup & audit** | Repo, env, Kaggle Notebook with dataset attached, EDA, audit report | 2 | `reports/data_audit.md` written; feature candidates listed |
| **P1 Data pipeline** | Join, uid, chronological split, **seal test**, preprocessing fit on train | 3 | `artifacts/splits/manifest.json` + sealed hashes committed |
| **P2 Model core** | TabTransformer + V0, training loop, early stopping, logging | 4 | V0 and V1 train end-to-end; val PR-AUC well above B0 |
| **P3 Experiments** | V2, V3, 5 seeds, hyperparameter sweep, calibration, threshold | 3 | Model selected on validation; `threshold.json`, calibrator saved |
| **P4 Sealed evaluation** | Pre-register → test once → bootstrap, slices, sanity S1–S3, robustness, Kaggle submission | 2 | `reports/results.md` filled from template |
| **P5 App** | 5 pages, shared inference, Verification Challenge, QA tests | 5 | All `docs/04` QA tests pass |
| **P6 Report & rehearsal** | Report, model card, slides, two full demo rehearsals, viva drill | 3 | Demo under 6 min, all viva answers drafted |
| P7 Stretch A | RTD pretraining, label-fraction experiment | 3–4 | Label-efficiency plot with CIs |
| P8 Stretch B | India model, separate pipeline | 3 | Separate results section, synthetic caveat |

**If time is short:** P0→P4 plus the Verification Challenge and Model Lab pages is the minimum that wins the argument. Stretch A beats Stretch B on value per day.

**Compute:** train on Kaggle Notebooks (dataset mounts directly, free GPU) or Colab T4. Run the app locally on a laptop, with no internet dependency during the demo.

---

## 7. Repository structure

```text
FraudLens/
├── PLAN.md
├── docs/                          # this plan's supporting specs
├── configs/
│   ├── features_ieee.yaml         # final feature list (version-controlled)
│   └── train_v{0..4}.yaml         # one config per experiment
├── data/                          # gitignored
│   ├── raw/                       # Kaggle CSVs — never committed or redistributed
│   └── processed/                 # parquet splits
├── artifacts/                     # gitignored except small json
│   ├── splits/manifest.json       # row-id ranges, prevalence, hashes  (committed)
│   ├── sealed/test_X.parquet      # features only
│   ├── sealed/answer_key.parquet  # TransactionID, isFraud — read ONLY by evaluate.py and reveal.py
│   └── models/<run_id>/           # model.pt, preprocessor.pkl, calibrator.pkl, threshold.json, model_card.json
├── src/fraudlens/
│   ├── data/      audit.py  build_splits.py  preprocess.py  features.py
│   ├── models/    tab_transformer.py  mlp_ablation.py  pretrain_rtd.py
│   ├── train.py   predict.py (single inference path)   calibrate.py
│   ├── evaluation/ evaluate.py  bootstrap.py  sanity.py  slices.py  robustness.py
│   └── challenge/ reveal.py  commit_log.py
├── app/           Home.py  pages/1_Score_CSV.py  2_Verification.py  3_Investigate.py  4_Model_Lab.py  5_Live_Retrain.py
├── reports/       data_audit.md  preregistration.md  results.md  model_card.md  figures/
├── tests/         test_no_label_leak.py  test_app_matches_offline.py  test_schema.py  test_unknown_categories.py
├── requirements.txt
└── README.md
```

---

## 8. Definition of done

- [ ] TabTransformer (V1) and the transformer-removed ablation (V0) implemented in PyTorch from scratch.
- [ ] Chronological split with sealed answer key; preprocessing fit on train only; manifest + hashes committed.
- [ ] Selected model chosen on validation only; threshold and calibration fit on validation only.
- [ ] Pre-registration committed before the single test run.
- [ ] Test results: PR-AUC (95% CI), ROC-AUC, precision/recall/F1, confusion matrix, recall at 1/2/5% alert budgets, calibration curve.
- [ ] V0 vs selected model: paired-bootstrap difference with CI, reported whichever way it falls.
- [ ] Sanity checks S1–S3 reported; S1 collapses to prevalence.
- [ ] Seen-uid vs unseen-uid slice reported.
- [ ] Robustness curve (masked categorical tokens) for V0 vs selected model.
- [ ] Kaggle late-submission score recorded with screenshot.
- [ ] FraudLens app: scoring a compatible CSV, Verification Challenge (commit-then-reveal), What-if labelled hypothetical, Model Lab showing measured numbers only.
- [ ] `test_app_matches_offline.py` passes: app scores = offline scores.
- [ ] Report, model card, demo rehearsed twice, viva doc answers rehearsed.

---

## 9. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| V1/V2 does not beat V0 (attention adds ~nothing) | Medium | High for narrative | V2 bucketed tokens; Stretch A pretraining is where the paper claims the biggest gain. If still no gain, **report it as a finding** with CIs. An honest negative ablation still defends well. |
| Professor asks "how does it compare with XGBoost?" | High | Medium | Kaggle leaderboard context (winning private ROC-AUC ≈ 0.945, verify on leaderboard); the paper itself claims parity with tree ensembles, not superiority. Offer the 1-day add-on if he permits. |
| Entity leakage inflates scores | High | High | Chronological split; unseen-uid slice; S1/S2 sanity checks |
| High-cardinality columns (card1 ~13k values) overfit/memorise | Medium | Medium | Min-frequency 10 → UNK; embedding dropout; unseen-uid slice exposes it |
| Training instability (NaN loss, collapse to all-zero) | Medium | Medium | Grad clipping 1.0, AdamW, warmup, pos_weight sweep, monitor val PR-AUC not loss |
| App numbers differ from report | Low | High | One `predict.py`; equality test in CI |
| Demo machine / Wi-Fi failure | Low | High | Fully offline app; recorded backup video; static results PDF |
| Kaggle late submission closed | Low | Low | Skip; local sealed test remains primary |
| Kaggle data terms | — | — | Never commit or publish raw or derived row-level data; demo CSVs stay local |

---

## 10. Future work (stated in report, not built)
Bank-statement anomaly analysis; PDF/image statement parsing; streaming deployment and drift monitoring; delayed-label (chargeback) feedback loops; FT-Transformer comparison (tokenises numerics natively); a tree-ensemble comparison if permitted.

## 11. References
- Huang, X. et al. (2020). *TabTransformer: Tabular Data Modeling Using Contextual Embeddings.* arXiv:2012.06678
- IEEE-CIS Fraud Detection (Kaggle competition data and host data-description discussion)
- Jain, S. & Wallace, B. (2019). *Attention is not Explanation.* NAACL
- Gorishniy, Y. et al. (2021). *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer) — related work only
- Multi-Dimensional Banking Dataset for Fraud Research, Mendeley Data (synthetic, CC BY 4.0) — Stretch B
