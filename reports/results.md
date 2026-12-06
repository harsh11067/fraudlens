# FraudLens — results (SYNTH: FraudLens-Synth, IEEE-CIS schema replica)

Evaluated 2026-12-06T21:26:19+00:00 at commit `473aec86c2`. Selected **V3** `V3_s0`, pre-registered in `reports/preregistration.md`.

## Data

| Split | Rows | Fraud | Prevalence | Days |
|---|---|---|---|---|
| train | 406,855 | 13,767 | 0.0338 | 128.6 |
| val | 87,183 | 5,311 | 0.0609 | 26.9 |
| test | 87,183 | 3,292 | 0.0378 | 26.5 |

## Main result (sealed test, single pre-registered run)

| Metric | Value | 95% CI |
|---|---|---|
| PR-AUC | 0.8314 | [0.8172, 0.8448] (day-block: [0.8138, 0.8485]) |
| ROC-AUC | 0.9530 | [0.9471, 0.9586] |
| Precision @ t_f1 | 0.8835 | |
| Recall @ t_f1 | 0.8569 | |
| F1 @ t_f1 | 0.8700 | |
| Recall @ 1% / 2% / 5% budget | 0.246 / 0.489 / 0.896 | |
| Precision @ 1% / 2% / 5% budget | 0.928 / 0.923 / 0.676 | |
| Brier / ECE | 0.0087 / 0.0008 | |
| Accuracy @ t_f1 (for reference) | 0.9903 | always-legit = 0.9622 |

Confusion matrix @ t_f1 = 0.5000: TP 2,821 · FP 372 · FN 471 · TN 83,519

## Transformer ablation (paired bootstrap on the sealed test)

Selected − transformer-removed partner (`V0_v3_s0`): Δ PR-AUC = **+0.0119** [+0.0056, +0.0190]; Δ ROC-AUC = +0.0083 [+0.0047, +0.0120].

## Comparison (test; 5-seed mean ± std)

| Model | val PR-AUC | test PR-AUC | test ROC-AUC | Recall@2% | mean Δ PR-AUC vs partner |
|---|---|---|---|---|---|
| B0 constant | nan | 0.0378 ± 0.0000 | 0.5000 | 0.020 |  |
| B1 random | nan | 0.0371 ± 0.0000 | 0.4948 | 0.021 |  |
| V2 | 0.8760 | 0.8305 ± 0.0028 | 0.9459 | 0.487 | +0.0094 vs V0_v2 |
| V0 | 0.8681 | 0.8213 ± 0.0049 | 0.9457 | 0.482 |  |
| V0_v2 | 0.8692 | 0.8210 ± 0.0049 | 0.9456 | 0.482 |  |
| V0_v3 | 0.8724 | 0.8262 ± 0.0040 | 0.9486 | 0.485 |  |
| V1 | 0.8751 | 0.8296 ± 0.0033 | 0.9464 | 0.486 | +0.0083 vs V0 |
| V3 | 0.8783 | 0.8359 ± 0.0020 | 0.9516 | 0.489 | +0.0097 vs V0_v3 |
| V4 | 0.8770 | 0.8400 ± 0.0023 | 0.9513 | 0.490 | +0.0138 vs V0_v3 |

## Sanity checks

| Check | Result | Pass? |
|---|---|---|
| S1 shuffled labels | PR-AUC 0.0379 vs prevalence 0.0378 | ✅ |
| S2 TransactionID only | ROC-AUC 0.5000 | ✅ |
| S3 TransactionDT only | ROC-AUC 0.5000 (time-drift signal, documented) | n/a |
| S4 preprocessor refit | identical transform, vocab unchanged | ✅ |
| S5 app = offline | `tests/test_app_matches_offline.py` | see pytest |

## Conformal prediction sets (α fit on val, coverage measured on sealed test)

| α | target | coverage (fraud) | coverage (legit) | share 'uncertain' |
|---|---|---|---|---|
| 0.05 | 0.95 | 0.909 | 0.950 | 0.035 |
| 0.10 | 0.90 | 0.826 | 0.898 | 0.000 |
| 0.20 | 0.80 | 0.671 | 0.798 | 0.000 |

## Slices

| Slice | n | Fraud | PR-AUC [CI] | Recall @ global t_b2 |
|---|---|---|---|---|
| uid seen in train | 73,429 | 832 | 0.6085 [0.573, 0.645] | 0.423 |
| uid unseen (new accounts) | 13,754 | 2,460 | 0.9017 [0.889, 0.914] | 0.222 |
| ProductCD = C | 10,706 | 1,192 | 0.8870 [0.868, 0.907] | 0.137 |
| ProductCD = H | 6,929 | 125 | 0.5981 [0.498, 0.682] | 0.024 |
| ProductCD = R | 7,265 | 99 | 0.5896 [0.482, 0.692] | 0.000 |
| ProductCD = S | 3,898 | 97 | 0.7868 [0.691, 0.881] | 0.052 |
| ProductCD = W | 58,385 | 1,779 | 0.8158 [0.801, 0.835] | 0.408 |
| has_identity = 1 | 24,426 | 1,492 | 0.8538 [0.836, 0.874] | 0.126 |
| has_identity = 0 | 62,757 | 1,800 | 0.8090 [0.789, 0.827] | 0.394 |
| amount Q1 | 21,602 | 743 | 0.8294 [0.797, 0.859] | 0.191 |
| amount Q2 | 21,821 | 500 | 0.7287 [0.690, 0.778] | 0.066 |
| amount Q3 | 21,817 | 619 | 0.7654 [0.725, 0.797] | 0.120 |
| amount Q4 | 21,943 | 1,430 | 0.8836 [0.867, 0.901] | 0.453 |
| test period, first half | 41,297 | 1,549 | 0.8444 [0.827, 0.863] | 0.296 |
| test period, second half | 45,886 | 1,743 | 0.8199 [0.797, 0.839] | 0.251 |

## Robustness (PR-AUC vs % of categorical tokens corrupted)

| Model | Mode | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| selected | missing | 0.8344 | 0.8314 | 0.8271 | 0.8179 | 0.7871 |
| selected | noisy | 0.8344 | 0.8241 | 0.8065 | 0.7713 | 0.6360 |
| transformer removed | missing | 0.8225 | 0.8187 | 0.8156 | 0.8114 | 0.7975 |
| transformer removed | noisy | 0.8225 | 0.8126 | 0.7995 | 0.7807 | 0.7262 |

## Label efficiency (Stretch A: RTD pretraining)

| Labelled fraction | scratch | pretrained |
|---|---|---|
| 1% | 0.7463 ± 0.0095 | 0.7892 ± 0.0176 |
| 5% | 0.8082 ± 0.0074 | 0.8260 ± 0.0041 |
| 10% | 0.8216 ± 0.0038 | 0.8338 ± 0.0040 |
| 25% | 0.8306 ± 0.0004 | 0.8402 ± 0.0017 |
| 100% | 0.8364 ± 0.0019 | 0.8413 ± 0.0015 |

## Failed experiments and limitations

See `reports/runs.csv` for every run (including configs that lost the search). All numbers above come from **FraudLens-Synth**, a simulator with the IEEE-CIS schema; they show the pipeline works end to end and must be re-run on IEEE-CIS (`make ieee`) before any claim about real fraud.
