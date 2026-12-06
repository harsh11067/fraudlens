# Pre-registration — FraudLens final evaluation

Written by `evaluate.py preregister` and committed to git **before** the sealed test set is scored.
The commit timestamp proves that the model, threshold and test files were fixed before results existed.

| Item | Value |
|---|---|
| Date (UTC) | 2026-12-06T21:25:59+00:00 |
| Data source | `synth` (FraudLens-Synth: IEEE-CIS schema replica — results are SYNTH) |
| Git commit of code | `a8342e273f5bd4c8f808dd3bba573db397a9f356` |
| Selected variant | **V3** (highest mean val PR-AUC over 5 seeds: 0.8783 ± 0.0008) |
| Selected run_id | `V3_s0` (seed with the highest val PR-AUC) |
| Ablation partner (transformer removed) | `V0_v3_s0` |
| SHA-256 model.pt | `d05ecce404048e4ea2a36a599400a50c6d2aca4dfa62f983fa58be7639370244` |
| SHA-256 preprocessor.pkl | `dd1c78c181bb8a89727014a031e4398e1bf70571063d9f8789fd1ce152826c9a` |
| SHA-256 sealed/test_X.parquet | `33903f40095fd2d4ec9160a6bc3adb2fc989d6b746cae91cc68f375dc24440b6` (= manifest) |
| SHA-256 sealed/answer_key.parquet | `a3d0d9cc3f1583dbe75a652999ff1f53017c5ad2f8f6ad8e035aba33701f66ed` (= manifest) |
| Calibrator | isotonic (2-fold cross-fitted val Brier: {"temperature": 0.01031, "platt": 0.01012, "isotonic": 0.01002}) |
| Decision threshold | t_f1 = 0.500000 (fit on val) |
| Alert budgets | t_b1 = 0.930693, t_b2 = 0.930693, t_b5 = 0.902077 |
| Conformal (α = 0.10) | fraud ∈ set ⇔ logit ≥ 1.6848; legit ∈ set ⇔ logit ≤ -3.8165 |

**Primary metric:** PR-AUC on the full sealed test set, 95% bootstrap CI (1000 resamples), plus a day-block bootstrap.
**Comparison claim to test:** selected − transformer-removed partner, paired bootstrap 95% CI on PR-AUC.
**Slices:** seen/unseen uid; ProductCD; has_identity; amount quartiles; first/second half of the test period.
**Sanity checks:** S1 shuffled labels, S2 TransactionID-only, S3 TransactionDT-only, S4 preprocessor refit, S5 app = offline.
**Conformal claim:** label-conditional coverage on the sealed test ≥ 90% for each class (checked, not assumed).
