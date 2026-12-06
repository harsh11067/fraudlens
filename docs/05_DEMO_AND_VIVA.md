# 05 — Demo Script and Viva Preparation

## 1. Demo script (≈6 minutes)

| Time | Show | Say (gist, not a script to read) |
|---|---|---|
| 0:00–0:40 | Title slide → data card | "Fraud detection on 590k real card transactions from IEEE-CIS. Fraud is ~3.5%, so accuracy is meaningless — always saying 'legit' is 96.5% accurate. We measure PR-AUC and how much fraud we catch per alert budget." |
| 0:40–1:30 | Architecture diagram (Model Lab) | "Each categorical column becomes a token. Self-attention runs across the columns of one transaction, so the email domain's meaning can depend on device and amount. Numeric features join after. We also bucket key numerics into tokens so attention sees them." |
| 1:30–2:00 | **Live Retrain** (optional): professor types a seed, start it | "This trains from scratch while we continue. It'll score lower than the full model because it uses less data — that's expected." |
| 2:00–3:30 | **Verification Challenge**: professor's seed, 3–5 single transactions (fraud-enriched), then batch n=2,000 | "Prediction is locked and hashed before the label is read. … Batch metrics match the offline report within the confidence interval." |
| 3:30–4:15 | **Investigate & What-if** on a flagged transaction | "Occlusion shows which fields drove this score. Attention map for context — attention isn't proof of why. Now an edited, hypothetical version: amount up, email domain changed — the probability moves. No label exists for edits, so this shows behaviour, not accuracy." |
| 4:15–5:30 | **Model Lab**: comparison table, V0 ablation Δ with CI, shuffle test, unseen-account slice, Kaggle score | "Removing the transformer changes PR-AUC by Δ [CI]. Shuffled labels collapse to chance, so there's no leakage. On accounts never seen in training, performance is ___ — that's the honest number. Kaggle scored our predictions on labels we never had: ___." |
| 5:30–6:00 | Live Retrain result + limitations slide | "Different seed, similar range. Limitations: anonymised features, account-level labels, e-commerce rather than ledger data, no drift monitoring." |

Rehearse twice with a timer. Cut Live Retrain first if over time.

## 2. Pre-demo checklist
- [ ] App runs from a fresh terminal with **Wi-Fi off**.
- [ ] Correct `run_id` loaded; Home page hashes match `preregistration.md`.
- [ ] `pytest` all green that morning.
- [ ] Challenge log cleared (or new session salt).
- [ ] Browser zoom set so tables are readable on the projector.
- [ ] Backup: screen recording of a full demo run, plus a `results.pdf` with all figures.
- [ ] Laptop charger; HDMI/USB-C adapter.
- [ ] Blind-file mode files exported on a USB stick, in case the professor wants to hold the key.

## 3. Likely questions and answers

**Model**

1. **Why TabTransformer instead of a plain MLP?**
   An MLP treats each category embedding independently. TabTransformer contextualises them: the same email domain gets a different representation depending on the device, product and other columns. Whether that helps *here* is tested directly by V0 (identical model, transformer removed): Δ = ___ [CI].

2. **Numeric features don't go through attention in the paper — isn't that a weakness?**
   Yes, it's a known limitation (FT-Transformer addresses it by tokenising numerics). We stayed within TabTransformer and added quantile-bucketed numeric tokens (V2), keeping raw numerics in the concat path. V1 vs V2 measures the effect.

3. **What is attention computed over?**
   Over the m column tokens of a single transaction, not over different transactions. Cost is O(m²·d) per row, cheap at m ≈ 60.

4. **How did you choose hyperparameters?**
   A random search on the validation split only, ranked by val PR-AUC. The top configs were re-run with 5 seeds, and the other variants reuse the winning settings so comparisons isolate one change.

5. **Does the attention map explain the decision?**
   No. Attention weights aren't faithful explanations (Jain & Wallace 2019). Our primary explanation is occlusion: masking a feature and measuring the probability change. Attention is shown as context, with that caveat on screen.

**Evaluation**

6. **Why not accuracy?**
   Prevalence is ~3.5%, so the all-legit model is 96.5% accurate with zero recall. PR-AUC's baseline equals prevalence, so it reflects fraud-ranking skill.

7. **How do you know there's no leakage?**
   Chronological split; preprocessing fit on train only; shuffled-label model collapses to chance (S1); a TransactionID-only model is at chance (S2); the answer key is in a separate file that the inference code can't read (tested).

8. **How do you know you didn't tune on the test set?**
   The model, threshold and calibrator were chosen on validation. Hashes of the model and sealed test file were committed in `preregistration.md` before the single test run — git timestamps show the order. Kaggle also scored us on labels we never had.

9. **Why a time-based split instead of random?**
   Fraud patterns drift, and in this dataset labels propagate across a fraudulent account's transactions. A random split puts the same account on both sides and inflates scores. Time-based mirrors deployment: train on the past, predict the future.

10. **Your recall is X% — isn't that low?**
    The threshold trades precision against recall, and it was set on validation to maximise F1. The budget view is more useful: reviewing the top 2% of transactions catches ___% of fraud. A bank picks the operating point by analyst capacity.

11. **What do the probabilities mean?**
    They're calibrated on validation (temperature/isotonic). The reliability diagram shows predicted vs observed fraud rate. Without calibration, class-weighted training inflates them.

**Data**

12. **The brief says *bank* transactions — IEEE-CIS is e-commerce.**
    They're payment-card transactions (bank-issued cards) processed by Vesta, with card, billing-address and device attributes — the closest large, real, labelled dataset publicly available. Real bank ledgers with fraud labels aren't public. [If Stretch B is done:] We also trained a separate model on an India-centred synthetic banking dataset; those results are labelled synthetic.

13. **Most columns are anonymised — how do you interpret anything?**
    We can't fully, and say so. Interpretation relies on readable fields (amount, product, card type, email domain, device, hour) plus occlusion importance. That's a real limitation of the dataset.

14. **How were the labels created?**
    Chargeback-based, with propagation to linked account/email/address transactions (per the host's description). So part of the signal is "known bad account". That's why we report the unseen-account slice separately: ___.

15. **How do you handle a category the model never saw?**
    It maps to `<UNK>`; the app counts unknown tokens per row and shows them. Embedding dropout during training teaches the model to cope with `<UNK>`.

16. **Why no SMOTE?**
    SMOTE interpolates between feature vectors. Interpolating categorical IDs produces meaningless values. We use class-weighted loss and choose the threshold on validation.

**Comparison and scope**

17. **How does it compare with XGBoost?**
    Tree models weren't permitted. For context: the paper itself claims TabTransformer *matches* tree ensembles rather than beats them, and the IEEE-CIS winners (≈0.945 private ROC-AUC) used trees plus heavy feature engineering. Our Kaggle score is ___ on the same hidden labels. [If allowed, add an XGBoost row with identical splits.]

18. **Is it production ready?**
    No. It's missing drift monitoring, delayed-label (chargeback) feedback, latency SLAs, fairness review and a human review workflow. It's a research prototype with a rigorous evaluation.

19. **What was the most surprising or failed result?**
    [Fill honestly from `results.md` — e.g. V1 vs V0 gap, a feature that didn't help, a config that diverged.]

20. **If you had more time?**
    Pretraining on more unlabeled data, FT-Transformer comparison, a temporal model of each account's transaction sequence, cost-sensitive thresholds using transaction amount.

## 4. Slide outline (8–10 slides)
1. Problem and why accuracy lies
2. Dataset: size, prevalence, label definition, caveats
3. TabTransformer architecture (diagram) + our V2 extension
4. Leakage-safe protocol: chronological split, sealing, pre-registration
5. Main result with CIs + confusion matrix
6. Ablation (V0 vs V1/V2) + sanity checks
7. Slices: unseen accounts; robustness curve
8. Stretch A label-efficiency (if done)
9. Kaggle independent score
10. Limitations and future work
