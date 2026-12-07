# Pre-registration — FraudLens final evaluation

Written by `evaluate.py preregister` and committed to git **before** the sealed test set is scored.
The commit timestamp proves that the model, threshold and test files were fixed before results existed.

| Item | Value |
|---|---|
| Date (UTC) | 2026-12-07T01:29:50+00:00 |
| Data source | `ieee` (IEEE-CIS) |
| Git commit of code | `01e9429d685532ddbcfc478cb5c43296c46d5a98` |
| Selected variant | **V2** (highest mean val PR-AUC over 5 seeds: 0.5549 ± 0.0062) |
| Selected run_id | `search3_V2_s3` (seed with the highest val PR-AUC) |
| Ablation partner (transformer removed) | `V0_v2_s3` |
| SHA-256 model.pt | `7461ff1030c36778e4ab77039c120fa6f40dd910fef8a84e16d28cc731c92a53` |
| SHA-256 preprocessor.pkl | `4510c670631a7f3d7c5d84d148627c664733b65a2fcda215b3e03a8d0d43fb40` |
| SHA-256 sealed/test_X.parquet | `df6693345793963e1048eeda540dc8bb2a684c3f853fb9e109bdef7f14c9625a` (= manifest) |
| SHA-256 sealed/answer_key.parquet | `686cea3048807b1fd1ba0be43a63427b675ef8df0c6a0834a387175f8b4a000a` (= manifest) |
| Calibrator | isotonic (2-fold cross-fitted val Brier: {"temperature": 0.05732, "platt": 0.02165, "isotonic": 0.0209}) |
| Decision threshold | t_f1 = 0.285714 (fit on val) |
| Alert budgets | t_b1 = 0.722222, t_b2 = 0.463636, t_b5 = 0.100000 |
| Conformal (α = 0.10) | fraud ∈ set ⇔ logit ≥ -3.6688; legit ∈ set ⇔ logit ≤ -0.5889 |

**Primary metric:** PR-AUC on the full sealed test set, 95% bootstrap CI (1000 resamples), plus a day-block bootstrap.
**Comparison claim to test:** selected − transformer-removed partner, paired bootstrap 95% CI on PR-AUC.
**Slices:** seen/unseen uid; ProductCD; has_identity; amount quartiles; first/second half of the test period.
**Sanity checks:** S1 shuffled labels, S2 TransactionID-only, S3 TransactionDT-only, S4 preprocessor refit, S5 app = offline.
**Conformal claim:** label-conditional coverage on the sealed test ≥ 90% for each class (checked, not assumed).
