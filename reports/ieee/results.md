# FraudLens — results

Evaluated 2026-12-07T01:30:03+00:00 at commit `d6421fb6e1`. Selected **V2** `search3_V2_s3`, pre-registered in `reports/preregistration.md`.

## Data

| Split | Rows | Fraud | Prevalence | Days |
|---|---|---|---|---|
| train | 413,378 | 14,538 | 0.0352 | 119.8 |
| val | 88,581 | 3,042 | 0.0343 | 31.4 |
| test | 88,581 | 3,083 | 0.0348 | 30.8 |

## Main result (sealed test, single pre-registered run)

| Metric | Value | 95% CI |
|---|---|---|
| PR-AUC | 0.4647 | [0.4460, 0.4818] (day-block: [0.4188, 0.5102]) |
| ROC-AUC | 0.8495 | [0.8408, 0.8583] |
| Precision @ t_f1 | 0.4690 | |
| Recall @ t_f1 | 0.4681 | |
| F1 @ t_f1 | 0.4685 | |
| Recall @ 1% / 2% / 5% budget | 0.244 / 0.375 / 0.538 | |
| Precision @ 1% / 2% / 5% budget | 0.848 / 0.652 / 0.375 | |
| Brier / ECE | 0.0245 / 0.0074 | |
| Accuracy @ t_f1 (for reference) | 0.9630 | always-legit = 0.9652 |

Confusion matrix @ t_f1 = 0.2857: TP 1,443 · FP 1,634 · FN 1,640 · TN 83,864

## Transformer ablation (paired bootstrap on the sealed test)

Selected − transformer-removed partner (`V0_v2_s3`): Δ PR-AUC = **-0.0085** [-0.0180, +0.0012]; Δ ROC-AUC = -0.0147 [-0.0196, -0.0093].

## Comparison (test; 5-seed mean ± std)

| Model | val PR-AUC | test PR-AUC | test ROC-AUC | Recall@2% | mean Δ PR-AUC vs partner |
|---|---|---|---|---|---|
| B0 constant | nan | 0.0348 ± 0.0000 | 0.5000 | 0.020 |  |
| B1 random | nan | 0.0349 ± 0.0000 | 0.4974 | 0.021 |  |
| V2 | 0.5549 | 0.4754 ± 0.0087 | 0.8528 | 0.383 | +0.0108 vs V0_v2 |
| V0 | 0.5479 | 0.4761 ± 0.0062 | 0.8624 | 0.370 |  |
| V0_v2 | 0.5363 | 0.4645 ± 0.0146 | 0.8573 | 0.370 |  |
| V0_v3 | 0.5362 | 0.4670 ± 0.0027 | 0.8591 | 0.370 |  |
| V1 | 0.5528 | 0.4818 ± 0.0085 | 0.8502 | 0.378 | +0.0056 vs V0 |
| V3 | 0.5532 | 0.4783 ± 0.0071 | 0.8451 | 0.383 | +0.0113 vs V0_v3 |
| V4 | 0.5518 | 0.4971 ± 0.0088 | 0.8601 | 0.390 | +0.0325 vs V0_v2 |

## Sanity checks

| Check | Result | Pass? |
|---|---|---|
| S1 shuffled labels | PR-AUC 0.1047 vs prevalence 0.0348 | ❌ |
| S2 TransactionID only | ROC-AUC 0.5043 | ✅ |
| S3 TransactionDT only | ROC-AUC 0.5043 (time-drift signal, documented) | n/a |
| S4 preprocessor refit | identical transform, vocab unchanged | ✅ |
| S5 app = offline | `tests/test_app_matches_offline.py` | see pytest |

## Conformal prediction sets (α fit on val, coverage measured on sealed test)

| α | target | coverage (fraud) | coverage (legit) | share 'uncertain' |
|---|---|---|---|---|
| 0.05 | 0.95 | 0.926 | 0.926 | 0.620 |
| 0.10 | 0.90 | 0.869 | 0.866 | 0.344 |
| 0.20 | 0.80 | 0.784 | 0.763 | 0.000 |

## Slices

| Slice | n | Fraud | PR-AUC [CI] | Recall @ global t_b2 |
|---|---|---|---|---|
| uid seen in train | 30,139 | 511 | 0.4808 [0.439, 0.521] | 0.364 |
| uid unseen (new accounts) | 58,442 | 2,572 | 0.4660 [0.449, 0.485] | 0.413 |
| ProductCD = C | 9,388 | 1,270 | 0.7232 [0.699, 0.745] | 0.649 |
| ProductCD = H | 2,562 | 164 | 0.4615 [0.378, 0.541] | 0.421 |
| ProductCD = R | 4,190 | 212 | 0.7018 [0.640, 0.748] | 0.646 |
| ProductCD = S | 2,973 | 144 | 0.4395 [0.357, 0.511] | 0.444 |
| ProductCD = W | 69,468 | 1,293 | 0.1620 [0.141, 0.181] | 0.120 |
| has_identity = 1 | 18,668 | 1,763 | 0.6585 [0.637, 0.679] | 0.611 |
| has_identity = 0 | 69,913 | 1,320 | 0.1702 [0.151, 0.194] | 0.130 |
| amount Q1 | 21,580 | 1,034 | 0.6218 [0.592, 0.649] | 0.546 |
| amount Q2 | 22,756 | 544 | 0.3987 [0.358, 0.438] | 0.325 |
| amount Q3 | 22,521 | 658 | 0.3942 [0.354, 0.432] | 0.356 |
| amount Q4 | 21,724 | 847 | 0.3777 [0.346, 0.408] | 0.322 |
| test period, first half | 41,989 | 1,274 | 0.4853 [0.456, 0.515] | 0.425 |
| test period, second half | 46,592 | 1,809 | 0.4519 [0.425, 0.474] | 0.391 |

## Robustness (PR-AUC vs % of categorical tokens corrupted)

| Model | Mode | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| selected | missing | 0.4775 | 0.4447 | 0.4189 | 0.3935 | 0.3520 |
| selected | noisy | 0.4775 | 0.4383 | 0.3975 | 0.3695 | 0.3044 |
| transformer removed | missing | 0.4859 | 0.4633 | 0.4429 | 0.4239 | 0.3876 |
| transformer removed | noisy | 0.4859 | 0.4663 | 0.4458 | 0.4310 | 0.3805 |

## Label efficiency (Stretch A: RTD pretraining)

| Labelled fraction | scratch | pretrained |
|---|---|---|
| 1% | 0.2601 ± 0.0077 | 0.3528 ± 0.0185 |
| 5% | 0.3138 ± 0.0215 | 0.4167 ± 0.0162 |
| 10% | 0.3500 ± 0.0270 | 0.4267 ± 0.0119 |
| 25% | 0.4061 ± 0.0183 | 0.4515 ± 0.0121 |
| 100% | 0.4699 ± 0.0021 | 0.4963 ± 0.0103 |

## Failed experiments and limitations

See `reports/runs.csv` for every run (including configs that lost the search). 
