# 03 — Evaluation Protocol

Goal: anyone, including a skeptical professor, can verify that (1) the model detects fraud on unseen data, (2) the transformer contributes, and (3) the numbers are not leakage, luck or post-hoc tuning.

---

## 1. Why accuracy is not reported as a headline
At ≈3.5% prevalence, a model that always predicts "legitimate" scores ≈96.5% accuracy and catches zero fraud. Accuracy appears only inside the confusion matrix, next to the always-legit baseline.

## 2. Metrics

| Metric | Meaning | Baseline value |
|---|---|---|
| **PR-AUC (average precision)** — primary | Ranking quality focused on the fraud class | = prevalence (~0.035) |
| ROC-AUC — secondary | Probability a random fraud scores above a random legit. Also the Kaggle competition metric | 0.5 |
| Precision / Recall / F1 at `t_f1` | Quality of the app's actual decisions | — |
| Confusion matrix at `t_f1` | TP, FP, TN, FN counts | — |
| **Recall @ alert budget 1% / 2% / 5%** | "If analysts can review the top k% of transactions, what share of fraud do they catch?" | = k% for random |
| Precision @ same budgets | How many alerts are real | = prevalence |
| Brier score + reliability diagram + ECE | Whether displayed probabilities mean what they say | — |

## 3. Selection discipline
- Hyperparameters, epochs, variant choice, threshold and calibrator: **validation split only**.
- The sealed test set is evaluated **once**, for the pre-registered model, after pre-registration is committed.
- Every V-model is also evaluated on test **after** the selected model's single run, purely for the comparison table. The selection is already frozen, so this cannot influence it. State this order in the report.

## 4. Pre-registration (`reports/preregistration.md`, committed before test run)

```markdown
# Pre-registration — FraudLens final evaluation
Date (UTC):
Git commit of code:
Selected model run_id:            (chosen by val PR-AUC, mean of 5 seeds)
SHA-256 model.pt:
SHA-256 preprocessor.pkl:
SHA-256 sealed/test_X.parquet:    (must equal manifest.json)
SHA-256 sealed/answer_key.parquet:(must equal manifest.json)
Primary metric: PR-AUC on full sealed test set, 95% bootstrap CI (1000 resamples)
Decision threshold: t_f1 = ____ (from threshold.json, fit on val)
Comparison claim to test: selected model − V0 PR-AUC difference; paired bootstrap 95% CI
Slices to report: seen/unseen uid; ProductCD; has_identity; amount bands
Sanity checks: S1 shuffled labels, S2 TransactionID-only, S3 TransactionDT-only
```

The commit timestamp proves the model and test hashes were fixed before results existed.

## 5. Uncertainty
- **Bootstrap CI:** resample test rows with replacement 1,000×, recompute each metric, report the 2.5–97.5 percentiles.
- **Paired bootstrap for comparisons:** in each resample, compute metric(model A) − metric(model B) on the *same* rows. If the 95% CI of the difference excludes 0, the difference is supported.
- **Seeds:** 5 seeds per final config, reported as mean ± std. Seed variance and bootstrap variance are different things; report both.
- **Optional, stronger:** block bootstrap by day (resample whole days). It respects time correlation and gives wider, more honest CIs. Report it if the plain CI looks suspiciously narrow.

## 6. Sanity checks (must be in the report)

| ID | Setup | Expected | If not |
|---|---|---|---|
| S1 | Selected architecture, **train labels shuffled** | Test PR-AUC ≈ prevalence | Leakage through features/preprocessing → stop and fix |
| S2 | Model with only `TransactionID` | ≈ chance | Row order encodes the label → investigate |
| S3 | Model with only `TransactionDT` | Small lift possible (fraud rate drifts over time) | Document as time drift; it's why the split is chronological |
| S4 | Preprocessor refit check | Vocab sizes and medians identical when `transform` runs on test | Refit bug |
| S5 | App vs offline | `test_app_matches_offline.py`: max abs diff ≤ 1e-6 | Inference-path divergence |

## 7. Slice analysis
Report PR-AUC (+ CI) and recall@2% for:
- **seen-uid vs unseen-uid**: accounts present in train vs new accounts. The unseen number is the honest "new behaviour" figure; expect it to be lower;
- `ProductCD` values;
- `has_identity` 0 / 1;
- `TransactionAmt` quartiles;
- test period first half vs second half (does performance decay with time → drift).

## 8. Robustness and label efficiency
- Robustness curve per model spec §7.
- Label-efficiency curve per model spec §5 (Stretch A).

## 9. Independent scoring — Kaggle late submission
1. Retrain the selected configuration on train + val with the number of epochs fixed from the val run. No early stopping on anything Kaggle-related.
2. Preprocess `test_transaction` + `test_identity` (rename `id-xx` → `id_xx`) with the train-fitted preprocessor.
3. Submit `TransactionID,isFraud` (probabilities) as a late submission (check it's still open).
4. Record the public and private ROC-AUC with a screenshot in `reports/figures/kaggle_score.png`.
5. Context line for the report: winning private-leaderboard ROC-AUC was ≈0.945 **(verify on leaderboard)**, achieved with heavy feature engineering and tree ensembles. Our score shows where a TabTransformer stands on the same hidden labels.

Kaggle holds the labels, so this is the one number nobody can accuse us of tuning.

## 10. Live verification (app; see 04_APP_SPEC §3)
- Batch mode on ≥2,000 sealed test rows must reproduce the offline metrics within their CI.
- Single-transaction mode uses commit-then-reveal logging.
- Small samples are stratified, and the UI explains why.

## 11. Results template (`reports/results.md`)

```markdown
## Data
| Split | Rows | Fraud | Prevalence | TransactionDT days |
|---|---|---|---|---|

## Main result (sealed test, single pre-registered run)
| Metric | Selected model (V_) | 95% CI |
|---|---|---|
| PR-AUC | | |
| ROC-AUC | | |
| Precision @ t_f1 | | |
| Recall @ t_f1 | | |
| F1 @ t_f1 | | |
| Recall @ 1% / 2% / 5% budget | | |
| Brier / ECE | | |

Confusion matrix @ t_f1 = ____ : TP __ FP __ FN __ TN __

## Comparison (test; 5-seed mean ± std; paired-bootstrap Δ vs V0)
| Model | PR-AUC | ROC-AUC | Recall@2% | Δ PR-AUC vs V0 [95% CI] |
|---|---|---|---|---|
| B0 constant | | 0.5 | | |
| V0 no transformer | | | | — |
| V1 TabTransformer | | | | |
| V2 + numeric tokens | | | | |
| V3 + velocity | | | | |
| V4 + pretraining | | | | |

## Sanity checks
| Check | Result | Pass? |
|---|---|---|

## Slices
| Slice | n | Fraud | PR-AUC [CI] | Recall@2% |
|---|---|---|---|---|

## Robustness (PR-AUC vs % masked tokens)
## Label efficiency (Stretch A)
## Kaggle late submission: public __ / private __
## Hardware & time: GPU __, train time per epoch __, inference ms/row __
## Failed experiments and limitations
```

Report **failed experiments** too: configs that diverged, features that didn't help, and the V0 result if attention didn't win.
