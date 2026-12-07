# TECHME — everything inside FraudLens, explained from the ground up

This is a study guide, not a README. Read it top to bottom once, then use it as a reference when someone asks
"why did you do it that way?". Every section points at the file that implements the idea, so you can read the
explanation and the code side by side.

> **Notation.** `x_cat` is the integer matrix of categorical tokens (rows × m columns), `x_num` the float
> matrix of numeric features (rows × c), `y ∈ {0,1}` the label (1 = fraud), `p` a predicted probability,
> `d` the embedding width. "Val" = validation split. "Sealed test" = the last 15% of time, never touched
> until the single pre-registered run.

---

## Contents

1. [The problem, and why accuracy lies](#1-the-problem-and-why-accuracy-lies)
2. [The data: IEEE-CIS and FraudLens-Synth](#2-the-data-ieee-cis-and-fraudlens-synth)
3. [Leakage: the four ways a fraud model fools you](#3-leakage-the-four-ways-a-fraud-model-fools-you)
4. [Turning a table into tokens](#4-turning-a-table-into-tokens)
5. [Past-only velocity features (and the searchsorted trick)](#5-past-only-velocity-features)
6. [Transformers from first principles](#6-transformers-from-first-principles)
7. [The TabTransformer, and what we changed](#7-the-tabtransformer-and-what-we-changed)
8. [Training: loss, optimiser, schedule, precision](#8-training-loss-optimiser-schedule-precision)
9. [Self-supervised pretraining (replaced-token detection)](#9-self-supervised-pretraining-replaced-token-detection)
10. [Calibration: making 0.3 mean 30%](#10-calibration-making-03-mean-30)
11. [Decisions: thresholds and alert budgets](#11-decisions-thresholds-and-alert-budgets)
12. [Conformal prediction: honest uncertainty](#12-conformal-prediction-honest-uncertainty)
13. [Statistics of evaluation: bootstrap, paired, block, seeds](#13-statistics-of-evaluation)
14. [Sanity checks S1–S5](#14-sanity-checks-s1s5)
15. [Pre-registration, hash commitments and Merkle trees](#15-pre-registration-hash-commitments-and-merkle-trees)
16. [Interpretability: attention, rollout, occlusion, counterfactuals](#16-interpretability)
17. [Robustness and the ablation logic](#17-robustness-and-the-ablation-logic)
18. [The website: how each WebGL/GLSL piece works](#18-the-website-how-each-webglglsl-piece-works)
19. [Running it on the real IEEE-CIS data](#19-running-it-on-the-real-ieee-cis-data)
20. [Going further: ideas that would stand out](#20-going-further)
21. [Glossary and reading list](#21-glossary-and-reading-list)
22. [What we found, and how to explain each result](#22-what-we-found-and-how-to-explain-each-result)

---

## 1. The problem, and why accuracy lies

A payment arrives. We have ~430 columns about it and must output a number: how likely is it fraud?

**Class imbalance.** In IEEE-CIS about 3.5% of transactions are fraud (FraudLens-Synth: 3.85%). A model
that always says "legitimate" is 96.5% *accurate* and catches nothing. Accuracy rewards the majority class,
so it is the wrong yardstick. We report it only to show why it is wrong (`evaluation/evaluate.py`,
`always_legit_accuracy`).

**What we measure instead.**

| Metric | Definition | Random baseline | Why |
|---|---|---|---|
| **PR-AUC** (average precision) | Area under precision vs recall as the threshold sweeps. Computed as `AP = Σ_k (R_k − R_{k−1}) P_k` | = prevalence (~0.035) | Focuses on the rare class. Moving from 0.035 to 0.5 is a big deal; ROC can look great while PR is poor. |
| ROC-AUC | P(random fraud scores higher than random legit) | 0.5 | Threshold-free ranking quality; the Kaggle metric. Insensitive to imbalance, which is why it is secondary. |
| Recall @ k% budget | Flag the top k% by score; what share of all fraud is in that queue? | = k% | Matches reality: a bank has N analysts and can review a fixed number of alerts per day. |
| Precision @ threshold | Of flagged rows, how many are fraud? | = prevalence | Analyst workload and customer friction. |
| Brier, ECE | Mean squared error of probabilities; average gap between predicted and observed rates | — | Whether "30%" means 30% (see §10). |

**Why PR-AUC's baseline is the prevalence.** A random ranking produces flagged sets whose precision equals
the fraud rate, at every recall level. So the PR "curve" is a flat line at height = prevalence.

---

## 2. The data: IEEE-CIS and FraudLens-Synth

### IEEE-CIS (Vesta, Kaggle 2019)
* `train_transaction.csv` (~590k × 394) + `train_identity.csv` (~144k × 41), joined on `TransactionID`
  (left join: only ~24% of transactions have identity info).
* Column families: `TransactionDT` (seconds from a reference, *not* a date), `TransactionAmt`, `ProductCD`,
  `card1–6`, `addr1–2`, `dist1–2`, `P_/R_emaildomain` (purchaser / recipient), `C1–14` (counts),
  `D1–15` (time deltas in days), `M1–9` (match flags), `V1–339` (Vesta engineered), `id_01–38`, `DeviceType`, `DeviceInfo`.
* **How labels were made.** A transaction is labelled fraud after a reported chargeback, and *then other
  transactions linked to the same account, email or address are labelled fraud too*. So labels are partly
  account-level. Consequence: a model can score well by recognising a known-bad account. That is why we
  report a **seen vs unseen account** slice (§13).
* **The `uid` trick.** `D1` ≈ days since the card was first seen, so `day − D1` is constant for one account.
  `uid = card1 + addr1 + (day − D1)` is a community-discovered account proxy. We use it only for slicing and
  velocity features, never as a model input (it would let the model memorise accounts). See `data/features.py::add_derived`.

### FraudLens-Synth (`src/fraudlens/data/synth.py`)
The real data needs a Kaggle login and its terms forbid publishing rows. So the repository ships a
**simulator with the same structure**: every named IEEE-CIS column plus V1–V114 (209 of the 434 columns), with the same
names, types, identity join and NaN patterns. It is not random noise; it is a small generative world:

* **Accounts** with persistent card, address, email, device fingerprint, circadian habit and spending scale.
  Arrival times follow a Poisson process with weekly seasonality and a holiday bump.
* **Four fraud mechanisms:**
  1. *Account takeover*: a burst on a real account, from a new device, at night, shipping far away, with a
     different recipient email and 2.5–9× the usual amount.
  2. *Card testing*: tiny amounts (with odd decimals) minutes apart, then 1–3 large cash-outs.
  3. *Fraud rings*: groups of accounts sharing 1–3 device fingerprints, mostly product C, often foreign cards.
     Rings start and stop over time, so the sealed test contains rings **never seen in training**.
  4. *Bust-out*: synthetic identities behave normally for weeks, then max out.
* **Contextual signal by design.** `anonymous.com` is common among legitimate *desktop W* shoppers and risky
  only for *mobile C + foreign card*. An email-domain embedding that ignores context cannot express that;
  attention can (§7).
* **Label realism:** missed chargebacks (label noise), friendly-fraud false labels, and **propagation** of
  labels to the owner's later transactions after an account takeover.
* The `C`, `D`, `M`, `V` and `id_*` columns are generated from latent, label-free quantities (history
  counts, device sharing, email risk priors, amount ratios), with the IEEE NaN patterns.

The simulator exists for engineering and for the public demo. **Claims about real fraud need `make ieee`.**

---

## 3. Leakage: the four ways a fraud model fools you

| Kind | What goes wrong | Our guard | Where |
|---|---|---|---|
| **Temporal** | A random split trains on the future and tests on the past; fraud patterns drift | Chronological 70/15/15 split by `TransactionDT` | `data/build_splits.py` |
| **Entity** | The same account appears in train and test; with propagated labels the model "recognises" it | Report the unseen-uid slice; `uid` is never an input | `evaluation/evaluate.py` slices |
| **Preprocessing** | Vocabularies, medians or bin edges fitted on all the data | `Preprocessor.fit` sees train only; `transform` never refits (sanity S4) | `data/preprocess.py` |
| **Target / process** | The label sneaks into features, or the test set is used for tuning | Answer key in a separate file opened by exactly two modules (unit-tested); pre-registration before one test run | `tests/test_no_label_leak.py`, §15 |

**Velocity features are the subtle one.** "How many transactions did this card make in the last hour" must
count only *strictly earlier* rows, including when two rows share a timestamp. See §5 and
`tests/test_velocity_past_only.py`.

---

## 4. Turning a table into tokens

`src/fraudlens/data/preprocess.py`

**Categorical → integer token.** For each categorical column we build a vocabulary of values seen ≥ 10 times
in train. Index 0 = `<MISSING>`, 1 = `<UNK/RARE>`, 2… = values by frequency. Why a min frequency? `card1` has
thousands of values; a value seen 3 times gets an embedding trained on 3 rows, which is memorisation. Rare
values share the `<UNK>` embedding instead.

**Derived categorical tokens** (`features.py`): `hour`, `weekday`, `email_match` (same / differ / only P /
only R / neither), `amt_decimals` (0–3; >2 decimals hints at currency conversion), `has_identity`,
`device_family` (regex: `SM-G930V` → samsung), `os_family`, `browser_family`.

**Bucketed numeric tokens (our V2 extension).** The original TabTransformer only attends over categorical
columns. Strong fraud signals are numeric (amount, counts). We cut 7 numerics into 16 train-quantile bins and
add each bin index as a token, so attention can form interactions like *high amount × night × new email*.
The raw numeric value still goes through the numeric path.

**Numeric features.** Heavy-tailed counts get `log1p`; possibly negative columns get the signed log
`sign(x)·log(1+|x|)`; then standardise with train mean/std and clip to ±5. NaN is filled with the train
median **plus** a binary "was NaN" indicator. In IEEE-CIS missingness itself is informative, since identity is
missing for most web purchases. Indicators with identical NaN patterns are deduplicated by hashing the boolean mask.

**V-column pruning.** 339 V columns are highly redundant. Group them by NaN pattern; within a group keep a
column only if its |Pearson ρ| ≤ 0.9 with every column already kept (prefer high-cardinality columns).
Fitted on a train sample.

---

## 5. Past-only velocity features

`features.py::velocity_features`. For each group (`uid`, `card1`): counts in the previous 1h / 24h / 7d,
log seconds since the previous transaction, amount ÷ running mean amount, and distinct emails / devices so far.

**The algorithm (O(n log n), no Python loops).**
1. Sort rows by `(group, time)` with `np.lexsort`.
2. Build a single sortable key `key = group_code · 10⁹ + t`. Every group occupies its own key range.
3. `start = searchsorted(key, group_code·10⁹)` gives the first row of the group.
4. `cur = searchsorted(key, key, side="left")` gives the first row with the **same** key, so rows at the same second
   are excluded: strictly earlier only.
5. Rows in the window `[t − w, t)`: `cur − max(searchsorted(key, key − w), start)`.
6. Running sums via a cumulative-sum array: `Σ before = cs[cur] − cs[start]`.
7. Distinct-so-far: mark the first occurrence of each `(group, value)` pair, cumulative-sum the marks.

The unit tests check that appending future rows never changes past values, that ties are excluded, and that
row order does not matter.

---

## 6. Transformers from first principles

**Self-attention.** Given tokens `H ∈ ℝ^{m×d}` (here m = columns of one row):

```
Q = H W_Q,  K = H W_K,  V = H W_V                (learned projections)
A = softmax(Q Kᵀ / √d_k)                          (m × m; row i = how much token i reads token j)
out = A V
```

Each output token is a weighted mix of all tokens, with weights computed from the content. The `√d_k` keeps
dot products from growing with dimension, which would saturate the softmax.

**Multi-head.** Split d into h heads of size d/h, attend separately, concatenate. Heads can specialise: one
links device ↔ browser, another amount ↔ product.

**The block** (pre-norm, as used here; see `models/tab_transformer.py::EncoderLayer`):

```
x = x + Dropout(MHSA(LayerNorm(x)))
x = x + Dropout(FFN(LayerNorm(x)))       FFN = Linear(d→4d) → GELU → Linear(4d→d)
```

Pre-norm (LayerNorm *before* the sub-layer) trains more stably than post-norm without warmup tricks.
Residual connections let gradients flow and let each layer learn a *correction*.

**Cost.** Attention is O(m²·d) per row. With m = 55 that is ~3k pairs per row, cheap. It runs across the
**columns of one row**, never across different transactions.

**Why it can help on tables.** An MLP over concatenated embeddings *can* learn interactions, but it has to
discover them from scratch in its first dense layer. Attention gives every field a dedicated, content-dependent
way to condition on every other field. The empirical question, whether that matters here, is exactly what the
V0 ablation answers.

---

## 7. The TabTransformer, and what we changed

Huang, Khetan, Cvitkovic, Karnin (2020), arXiv:2012.06678. Implemented from scratch in `models/tab_transformer.py`.

```
x_cat (B,m) → [E_j(x_j) ‖ c_j]  (B,m,d)     column embedding: value part (d − d/8) ‖ learned column id (d/8)
          → N × EncoderLayer      (B,m,d)     contextual embeddings
          → flatten               (B,m·d)
x_num (B,c) → LayerNorm           (B,c)
concat → MLP (Linear → ReLU → Dropout) × 2 → Linear → logit
```

* **Shared column embedding.** Part of each token is a per-column vector `c_j`, which tells the transformer *which
  column* a token came from (tabular columns have no order, so there are no positional encodings).
* **One embedding table with offsets.** Instead of m `nn.Embedding`s we keep one table and add per-column
  offsets. This is mathematically identical but needs one GPU lookup instead of 55, and it made training about
  10× faster here.
* **Attention maps.** `nn.TransformerEncoder` throws the attention weights away, so we wrote our own layer.
  During training it uses fused `scaled_dot_product_attention`; for explanation it computes the softmax explicitly.
* **Deviation from the paper.** The paper's MLP is {4ℓ, 2ℓ} with ℓ = input size, which would be ~8k units here.
  We cap it at (512, 256) or (1024, 512), a choice made by the search.

**Variants** (`scripts/run_experiments.py`): V0 = same model, transformer removed (`use_transformer=False`);
V1 = paper-faithful; V2 = + numeric bucket tokens; V3 = + velocity; V4 = best of V2/V3 + RTD pretraining.
V0 is trained on each feature set, so every comparison removes *only* attention.

**Related models worth knowing for the viva:** FT-Transformer (tokenises *every* numeric feature, usually
stronger), SAINT (adds attention *across rows*), TabNet (sequential feature selection), gradient-boosted trees
(XGBoost/LightGBM/CatBoost, still the default on tabular data). The paper claims TabTransformer *matches* tree
ensembles, not that it beats them.

---

## 8. Training: loss, optimiser, schedule, precision

`src/fraudlens/train.py`

* **Loss:** `BCEWithLogitsLoss(pos_weight=w)`:
  `L = −[w·y·log σ(z) + (1−y)·log(1−σ(z))]`. Weighting positives by w ≈ neg/pos (~27) makes each fraud count like
  27 legit rows. Side effect: the model's raw probabilities are inflated. Weighting multiplies the odds by w, so
  `p_raw/(1−p_raw) ≈ w · p/(1−p)`. Calibration (§10) undoes this.
* **Why no SMOTE:** SMOTE interpolates between feature vectors. Interpolating category IDs (halfway between
  "gmail" and "yahoo") is meaningless.
* **AdamW** (Adam with decoupled weight decay), **linear warmup for 1 epoch then cosine decay**. Warmup avoids
  huge early updates while Adam's moment estimates are still noisy.
* **Gradient clipping** at norm 1.0 guards against rare exploding steps.
* **bf16 autocast:** matmuls run in bfloat16 (8-bit exponent, so no loss scaling is needed) and are 3× faster
  than fp32 on this GPU. **Inference runs in fp32**, so scores are bit-stable across batch sizes, which the
  app-equals-offline test needs.
* **Early stopping on val PR-AUC** (not val loss: loss rewards calibration, while PR-AUC rewards ranking the rare
  class), patience 4, keep the best epoch's weights.
* **Embedding dropout:** at train time 10% of tokens are replaced by `<UNK>`. The model learns not to depend
  on any single field, and the robustness experiment tests exactly this.
* **Everything on the GPU:** the whole dataset fits in GPU memory, so batches are indexed from resident
  tensors with no DataLoader. An epoch over 407k rows takes ~12 s on an RTX 3050 laptop GPU.
* **Search discipline:** 8 random configurations on V2 (seed 0), top 2 re-run with 5 seeds, winner by mean val
  PR-AUC; every other variant reuses the winner's hyper-parameters. All runs, including the losers, are logged to
  `reports/runs.csv`.

---

## 9. Self-supervised pretraining (replaced-token detection)

`train.py::pretrain_rtd`. Idea from ELECTRA (Clark et al., 2020), proposed for tables in the TabTransformer paper.

1. Take unlabelled rows: train-split features + the unlabelled pool (Kaggle's test files). Local val and
   sealed test are **excluded** so evaluation stays clean.
2. Corrupt 30% of each row's tokens. Each replacement is drawn from that column's train marginal, implemented
   by gathering the same column from a random *other* row (`torch.gather` with random row indices).
3. Per-column binary heads on the contextual embeddings predict "was this token replaced?".
4. Keep the embeddings + transformer and attach a fresh head. Fine-tune with labels, with the encoder at 0.3× the learning rate.

Why it should help: to spot that "Windows 7 + mobile safari" is a replaced pair, the encoder must learn
which field combinations co-occur, and that is the same contextual knowledge fraud detection needs.
**Label-efficiency experiment:** fine-tune with 1/5/10/25/100% of labels, pretrained vs scratch, 3 seeds each.
The paper predicts the largest gain at the smallest fractions. Fraud labels arrive late via chargebacks, so this is realistic.

---

## 10. Calibration: making 0.3 mean 30%

`src/fraudlens/calibrate.py`

A model is **calibrated** if, among rows given probability p, a share p are fraud. Three calibrators, all fitted on val:

* **Temperature scaling:** `p = σ(z/T)`, one parameter. It sharpens or softens but cannot shift the base rate.
* **Platt scaling:** `p = σ(a·z + b)`, two parameters. The intercept b *can* undo pos_weight's odds inflation
  (from §8, a good b ≈ −log w).
* **Isotonic regression:** a free-form monotone step function. Most flexible, and it overfits when scored on its own fit data.

**Choosing fairly:** each calibrator is fitted on one chronological half of val and scored (Brier) on the other
half, then the reverse. The lowest cross-fitted Brier wins and is refitted on all of val.

**Brier** = mean (p − y)². **ECE** = Σ_bins (n_b/N)·|mean p − mean y|. **Reliability diagram**: equal-count
bins of predicted p vs observed fraud rate (log axes, because fraud lives in a thin tail).

---

## 11. Decisions: thresholds and alert budgets

* `t_f1`: the threshold maximising F1 on calibrated val scores. It is the app's default flag/pass decision.
* `t_b1, t_b2, t_b5`: the score quantiles that flag the top 1/2/5% of val. These define the risk bands
  critical / high / elevated / low.
* Both are fitted on val and written to `threshold.json`, which is committed in the pre-registration.
* In production a bank would rather minimise expected cost: `FN cost ≈ amount`, `FP cost ≈ review cost +
  customer friction`. Flag if `p·amount > (1−p)·c_review`. That is a natural extension (§20).

---

## 12. Conformal prediction: honest uncertainty

`calibrate.py::conformal_thresholds`, `conformal_set`. *This goes beyond the original plan.*

Instead of one score, output the **set of labels we cannot rule out** at error rate α. A row whose set is
{fraud, legit} is "uncertain": route it to a human.

**Label-conditional (Mondrian) split conformal**, on the raw logit z:
* Among val **frauds**, `q_f` = the ⌊α(n₁+1)⌋-th smallest logit. "fraud ∈ set" ⇔ z ≥ q_f.
* Among val **legit**, `q_l` = the ⌈(1−α)(n₀+1)⌉-th smallest logit. "legit ∈ set" ⇔ z ≤ q_l.

**Guarantee:** if val and future rows are exchangeable, `P(true label ∈ set | label = k) ≥ 1 − α` for each class
k. Proof sketch: a new fraud's logit is equally likely to fall in any of the n₁+1 rank positions among the val
frauds, so it is below the ⌊α(n₁+1)⌋-th one with probability ≤ α.

**Why on the logit, not the calibrated p?** All calibrators are monotone, so the sets depend only on logit ranks
and do not inherit the calibrator's fit on val.

**The honest part:** our test period is *later* than val and fraud drifts, so exchangeability is not guaranteed.
We therefore **measure** coverage on the sealed test (results table "Conformal prediction sets") instead of assuming it.

---

## 13. Statistics of evaluation

`src/fraudlens/evaluation/metrics.py`

* **Bootstrap CI:** resample the test rows with replacement 1,000 times, recompute the metric, take the
  2.5th–97.5th percentiles. This answers "how much would this number move with a different sample of the same size?".
* **Paired bootstrap** for "is model A better than B?": in each resample compute metric(A) − metric(B) on the
  **same** rows. Pairing removes the shared difficulty of the sample, so the CI is much tighter than comparing two separate CIs.
* **Day-block bootstrap:** resample whole days instead of rows. Transactions on one day are correlated (rings,
  campaigns), so row-level CIs are too narrow. Block CIs are wider and more honest.
* **Seeds vs bootstrap:** seed variance (5 trainings) measures training instability. Bootstrap variance
  measures test-sample noise. They are different things, and the report shows both.
* **Slices:** seen vs unseen accounts (the honest one), ProductCD, has_identity, amount quartiles, first vs second
  half of the test period (drift).

---

## 14. Sanity checks S1–S5

| ID | Setup | Expected | If it fails |
|---|---|---|---|
| S1 | Same architecture, **train labels shuffled** | Test PR-AUC ≈ prevalence | Something besides the features carries the label: a leak |
| S2 | Model on `TransactionID` only | ≈ chance | Row order encodes the label |
| S3 | Model on `TransactionDT` only | small lift possible | Documents time drift, which is why the split is chronological |
| S4 | Transform the test twice and compare; check vocab sizes | identical | `transform` is refitting something |
| S5 | `pytest tests/test_app_matches_offline.py` | max \|Δp\| ≤ 1e-6 | The app and the report use different code paths |

S2 subtlety: in IEEE-CIS `TransactionID` increases with time, so "ID only" partly equals "time only". If S2
shows a small lift, compare it with S3 before calling it a leak.

---

## 15. Pre-registration, hash commitments and Merkle trees

**Pre-registration** (`evaluate.py::preregister`). Before the sealed test is ever scored, a markdown file
records the selected run, SHA-256 hashes of `model.pt`, `preprocessor.pkl`, `test_X.parquet` and
`answer_key.parquet`, the threshold and the conformal cut-offs. It is then **committed to git automatically**.
The commit timestamp is public evidence that nothing was tuned after seeing test results. The `test` stage
refuses to run if the model hash no longer matches.

**Hash commitment** (`challenge/commit_log.py`). A commitment must be:
* *binding*: you cannot later claim a different value. SHA-256 is collision-resistant, so finding another
  record with the same hash is infeasible.
* *hiding*: the hash reveals nothing before you choose to open it. Appending a random 128-bit **salt**
  prevents guessing ("is it 0.42? hash it and compare").

`commit_hash = sha256(canonical_json(record) ‖ salt)`. Canonical JSON (sorted keys, fixed separators) makes the
byte string unique. The hash is shown on screen *before* the reveal. At the end of the session the salt is
published with the log, so anyone can recompute every hash. The **human's guess is in the same record**, so the
human-vs-model game is fair in both directions.

**Merkle tree** (batch mode). With 2,000 predictions, committing 2,000 hashes is clumsy. Instead, hash each
`TransactionID|prob` into a leaf, then repeatedly hash pairs (`h(left ‖ right)`) up to one **root**, and commit
only the root. Later, any single prediction can be proven to be in the batch with a log₂(n) ≈ 11-hash
**inclusion proof**. `verify_proof` recomputes the path to the root. This is the structure used by Git,
Bitcoin and Certificate Transparency logs.

**Stateless sessions, so it runs on serverless hosts.** A serverless function keeps no memory between
requests, and two requests from one visitor can land on different machines. The session log therefore travels
with the browser: it is `base64url(zlib(canonical_json(entries)))`, followed by an HMAC-SHA256 tag under a server
secret (`FRAUDLENS_SECRET`). Every request sends the token back. The server rejects a token whose tag does not
match (403), so the browser holds the log but cannot edit it. A transaction already revealed in a session
cannot be committed again (409). Per-commit salts are derived as `HMAC(secret, "salt|" + id)`, so they need no
storage either.

Batches raise one more problem. The token stores only the root, and opening the answer key needs the 2,000
probabilities behind it. Re-scoring them is unsafe: a model run on a CPU with different vector instructions
(or on a GPU) can differ in the last bits. Each leaf hashes the probability to 10 decimals, so the root would
change. Instead, the browser keeps the probabilities it was sent at commit time and returns them at reveal.
The server recomputes the batch's ids from `(seed, n, sampling)`, rebuilds the tree from the returned
probabilities, and opens the key only if the result equals the root it signed earlier (otherwise 409).
Changing even one probability by 10⁻⁶ fails, which the tests check. The proof is the same as before: the server
committed to every prediction before any label was read.

---

## 16. Interpretability

* **Attention maps** (`predict.py::explain`): per layer, per head, an m×m matrix. Row i = which fields field i
  read. **Caveat (Jain & Wallace, 2019):** attention weights are not faithful explanations. Different weights
  can give the same prediction, and the residual stream bypasses attention entirely. We show them as
  "where it looked", never "why".
* **Attention rollout** (Abnar & Zuidema, 2020): approximate information flow across layers by multiplying the
  per-layer matrices, with ½·I added for the residual path and rows renormalised. `attention_rollout()`.
* **Fraud − legit mean attention:** average maps over 1,500 val frauds and 1,500 legit rows and take the difference
  (diverging colours). It shows which field-pairs the model reads differently for fraud.
* **Occlusion** (the primary explanation): set one token to `<MISSING>` (or one numeric family to its train
  median) and measure Δ calibrated probability. It measures *sensitivity*, not causality, and it is model-agnostic.
* **Global importance:** blank one token for *all* val rows and measure Δ val PR-AUC.
* **Counterfactuals** (`predict.py::counterfactual`): a greedy search over readable fields for the smallest set of
  edits that flips the decision. It is clearly labelled *hypothetical* because edited rows have no ground truth. It
  doubles as an **evasion-cost** probe: if flipping needs only fields a fraudster controls, that is a weakness.
* **Contextual-embedding galaxy:** the output vector of the email-domain token for 5,000 val rows, projected to 3D
  by PCA. With attention, one domain spreads into many points; without it (V0), every row with that domain gets
  the *same* vector. This is the paper's main idea, shown directly.

---

## 17. Robustness and the ablation logic

* **Ablation (V0 vs V*):** identical model with `use_transformer=False`, trained on the same feature set,
  same hyper-parameters, same 5 seeds. The paired bootstrap Δ on the sealed test answers "does attention help?".
  If the CI includes 0 we say so; a negative ablation, reported honestly, defends well.
* **Robustness curve (paper claim 4):** at test time, replace k ∈ {0, 10, 20, 30, 50}% of categorical tokens
  with `<MISSING>` or with a random real value from another row (noise). Three random masks each, selected
  model vs ablation.

---

## 18. The website: how each WebGL/GLSL piece works

`web/src/`. React + TypeScript + three.js; charts are hand-made SVG following the dataviz rules (2 px lines,
≥ 8 px markers with surface-coloured rings, hairline grids, direct labels, hover tooltips, no dual axes).

**Visual identity: security printing.** Banknotes and cheques defeat forgery with *guilloché* (interlaced
engine-turned curves), microprint, intaglio engraving and UV-reactive inks. The site's job is to make a fraud
model's claims hard to fake, so it borrows that vocabulary: sage security-paper ground, spruce intaglio ink, Bodoni
Moda numerals (banknote denominations), Archivo for text. **Two data inks only:** carmine = fraud and ultramarine =
legit, validated for colour-blind separation. UV violet is reserved for cryptographic states (commit and reveal).

| Piece | File | How it works |
|---|---|---|
| Sealed vault (hero) | `VaultField.tsx` | 87k test points in one `THREE.Points` draw call. **Vertex shader**: maps (time, log amount) into the hero region, applies a fisheye lens around the cursor (`p = mouse + dir · (r/R)^0.55 · R`, so points near the centre spread apart = magnification), and grows revealed points. A **print-in** reveal sweeps a uniform `uProgress` over time order once on load. **Fragment shader**: draws sealed dots, UV rings, filled carmine or hollow ultramarine marks. A full-screen quad behind it draws **guilloché moiré**: two families of sinusoidal lines `v = 34y ± 0.9 sin(7x ± 2.6y) …`, antialiased with `fwidth` (screen-space derivative), so lines stay 1 px sharp at any zoom. Hover picking uses a CPU spatial hash grid. |
| Commit seal | `Seal.tsx`, `lib/guilloche.ts` | A hypotrochoid rosette `x = (R−r)cos t + d cos((R−r)t/r)` with R, r and d **seeded from the commitment hash**, so every commitment prints a unique seal, the way banknotes carry unique serials. |
| Ranking story | `RankingStory.tsx` | Two layouts per point stored as attributes (`aA` = time × amount, `aB` = rank × label strip). The vertex shader `mix(aA, aB, uMix)`; scrolling sets a target stage and `uMix` eases toward it. The alert budget dims points whose rank > 2%. |
| Attention heatmap | `Inside.tsx` | The m×m matrix is uploaded as a `FloatType` `DataTexture`. The fragment shader finds its cell (`floor(uv·m)`), applies a 5-stop sequential ramp (or a diverging carmine/ultramarine ramp with a grey midpoint for fraud − legit), draws 1 px paper gaps and a UV crosshair on the hovered row/column. |
| Risk terrain | `Terrain.tsx` | The model is scored on a 40 × 24 (amount × hour) grid and bilinearly upsampled to 120 × 72 vertices. The **engraving shader**: iso-probability contours every 0.05 (`fract(p·20)` + `fwidth` antialiasing), hatch lines whose width follows the Lambert shading (normals from `dFdx/dFdy`), and the **decision threshold as a carmine contour**. Height changes animate with cubic easing. Labels are HTML projected from 3D anchors each frame. |
| Embedding galaxy | `Galaxy.tsx` | PCA-3D points, size attenuated with depth (`2.6 / −mv.z`), two orbit-controlled views side by side (with and without attention). |

Performance: every render loop pauses when its canvas is off-screen (IntersectionObserver), and all
animation honours `prefers-reduced-motion`. Smooth scrolling comes from **Lenis**.

**Server** (`src/fraudlens/server/app.py`, FastAPI): the challenge (session, draw, commit, reveal, batch with
Merkle root, inclusion proofs, signed log download, blind-mode files), explain, what-if, surface and
counterfactual endpoints, CSV scoring with labels withheld, and **live retraining streamed over Server-Sent Events**.
It also serves the built front-end, so the demo runs fully offline.

**Hosted copy** (`scripts/build_deploy.py` → `deploy/`, a Vercel project). The bundle has one FastAPI function and
the static front end on the CDN. It uses a pinned CPU-only PyTorch wheel, so the GPU build and its CUDA libraries
are never installed. The installed dependencies come to about 1.2 GB, which needs Vercel's large-function
support. The function uses about 0.9 GB of RAM once warm, and about 1.5 GB at peak. Live retraining is switched off
(`FRAUDLENS_LIVE_TRAINING=0`), and the Retrain section charts the recorded runs instead. The script refuses to
build if the active pipeline is anything but FraudLens-Synth, because the challenge shows rows one by one. Real
IEEE-CIS results can appear only as an archived, aggregate-only result set (`reports/<name>/`) and as the model
behind the Input lab. On CPU, scores differ from the GPU-scored offline run by at most 10⁻⁴.
`tests/test_app_matches_offline.py` bounds that gap and requires the same decisions away from the threshold.

---

## 19. Running it on the real IEEE-CIS data

```bash
kaggle auth login                      # once; then accept the rules at kaggle.com/c/ieee-fraud-detection/rules
make clean-results ieee data train evaluate web test
make serve                             # http://127.0.0.1:8000
```

`build_splits.py` detects `data/raw/ieee/train_transaction.csv` and switches source automatically. The source
is written to the manifest and shown as a badge on every page. Expect real IEEE-CIS numbers to be **much lower**
than the synthetic ones. Good published TabTransformer-style models reach roughly ROC-AUC 0.90–0.93 locally;
the 2019 winners reached ≈ 0.945 private ROC-AUC with heavy feature engineering and tree ensembles (verify on the
leaderboard before quoting). For an independent score, retrain on train + val with the fixed epoch count, score
`test_transaction`, and submit a late submission on Kaggle.

---

## 20. Going further

Ideas that would make the project stand out further, roughly in order of value per day:

1. **Cost-sensitive thresholds**: optimise expected money saved (`amount × recall − review cost × alerts`)
   instead of F1, with a slider for analyst cost.
2. **Drift monitor**: PSI per feature and a rolling PR-AUC over the test period; trigger "retrain" when it decays.
3. **Delayed labels**: simulate chargebacks arriving 30–90 days late and train only on labels known *at that
   time*. This is the realistic setting and exposes optimistic evaluation.
4. **Sequence model per account**: a transformer over each `uid`'s last k transactions (attention across rows,
   like SAINT or TabBERT), combined with the per-row TabTransformer.
5. **FT-Transformer comparison**: tokenise every numeric feature, which is still within the "transformer for tables" family.
6. **Adversarial red team**: extend the counterfactual search with a cost per editable field and report the
   cheapest evasion per fraud mechanism.
7. **Fairness audit**: compare false-positive rates across regions (`addr1`) and device families, since
   friction falls on real customers.
8. **ONNX export + onnxruntime-web** so the model runs in the browser and the site can be hosted statically.

---

## 21. Glossary and reading list

**AP / PR-AUC**: area under the precision–recall curve. **Chargeback**: a disputed card payment reversed by the
issuer; the source of fraud labels. **Contextual embedding**: a token's vector after attention, so it depends
on the rest of the row. **ECE**: expected calibration error. **Exchangeability**: the joint distribution is
unchanged by reordering; the assumption behind conformal guarantees. **Merkle root**: one hash committing to a
whole list. **Occlusion**: importance measured by removing an input. **Prevalence**: the share of positives.
**Pre-registration**: fixing the analysis before seeing the outcome data. **uid**: the account proxy
card1 + addr1 + (day − D1).

* Huang et al. 2020, *TabTransformer: Tabular Data Modeling Using Contextual Embeddings*, arXiv:2012.06678
* Vaswani et al. 2017, *Attention Is All You Need*
* Gorishniy et al. 2021, *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer)
* Somepalli et al. 2021, *SAINT*; Grinsztajn et al. 2022, *Why do tree-based models still outperform deep learning on tabular data?*
* Clark et al. 2020, *ELECTRA* (replaced-token detection)
* Guo et al. 2017, *On Calibration of Modern Neural Networks* (temperature scaling)
* Angelopoulos & Bates 2021, *A Gentle Introduction to Conformal Prediction*; Vovk et al., *Algorithmic Learning in a Random World* (Mondrian conformal)
* Efron & Tibshirani 1993, *An Introduction to the Bootstrap*
* Jain & Wallace 2019, *Attention is not Explanation*; Abnar & Zuidema 2020, *Quantifying Attention Flow in Transformers*
* Merkle 1987, *A Digital Signature Based on a Conventional Encryption Function*
* IEEE-CIS Fraud Detection, Kaggle 2019: the host's data-description discussion explains the label definition

---

## 22. What we found, and how to explain each result

All numbers: FraudLens-Synth, sealed test, the one pre-registered run (`reports/results.md`). Expect to be asked about each.

**1. PR-AUC 0.831 (95% CI 0.817–0.845) against a random baseline of 0.038.** The interval comes from 1,000 row
bootstraps; the day-block interval (0.814–0.849) is only slightly wider, so day-level correlation does not inflate
confidence much here.

**2. Attention helps: Δ PR-AUC +0.012 (0.006–0.019), and 20 of 20 matched seed pairs agree.** This is the cleanest
claim in the project because the comparison changes exactly one thing. It is small in absolute terms. Say so, and
add that a constant 1.2-point PR-AUC gain at a fixed alert budget means more fraud caught per analyst hour.

**3. Validation and test disagree on the order of V3 and V4.** V3 had the best mean validation PR-AUC (0.8783 vs
0.8770); V4 is better on test (0.840 vs 0.836). The selection rule was fixed in advance, so V3 stays. This is
exactly why pre-registration exists: picking V4 now would be choosing on the test set.

**4. Validation scores are higher than test (0.878 vs 0.831).** The validation period contains a card-testing wave
(6.1% fraud vs 3.8% on test). Card testing is easy to catch (tiny amounts, bursts), and PR-AUC rises with
prevalence. That is a property of the periods, not overfitting: the gap is similar for every variant (0.037–0.047).

**5. Pretraining helps most when labels are scarce** (1%: 0.746 → 0.789; 100%: 0.836 → 0.841). That matches
the paper's semi-supervised claim and the ELECTRA intuition (§9).

**6. The robustness claim does not hold for noise.** Replacing 50% of categorical tokens with random real values
costs the attention model 0.198 PR-AUC and the ablation only 0.096. With blanking (missing values) the gap is smaller
(0.047 vs 0.025). Explanation: attention spreads information between fields, so a *wrong* token contaminates every
field that reads it, while a *missing* token is a value the model was trained on (embedding dropout, §8). The ablation
treats fields independently and so degrades more gently. A good answer in a viva: "the paper tested missing data;
adversarial or noisy values are a different threat model, and here attention is a liability".

**7. Conformal coverage fell short for fraud** (82.6% vs the 90% target at α = 0.10). The guarantee needs
exchangeability between calibration (validation) and test. The validation frauds are dominated by an easy
card-testing wave, so the fraud cut-off `q_fraud` was set too high for the harder test-period fraud. Measuring
coverage instead of assuming it is what exposed this. Fixes to mention: recalibrate on a rolling recent window, or
use weighted or adaptive conformal methods built for distribution shift.

**8. "Neither typical" appears instead of "both possible".** At α = 0.10 the two classes are so well separated that
90% of frauds score above 1.68 (logit) and 90% of legit rows below −3.82. A row in between is typical of
*neither* class: the conformal set is empty (9.8% of test rows). Treat it like an uncertain row and send it to a human.

**9. New accounts score higher (0.90) than known ones (0.61).** On real IEEE-CIS you would expect the opposite,
because labels propagate within an account. In the simulator, fraud rings and bust-out identities arrive on fresh
accounts, so fraud is 17.9% of new-account rows against 1.1% of the rest, and PR-AUC's floor is the slice's fraud
rate. Slices with different prevalence cannot be compared on PR-AUC alone; ROC-AUC or recall at a fixed threshold
are fairer for that.

**10. The 1% and 2% alert thresholds coincide (0.9307).** Isotonic calibration is a step function, so many top rows
share one calibrated value. Ties cost a little ranking resolution: the selected model's raw-logit PR-AUC is 0.834
against 0.831 after calibration. Calibrate for probabilities and rank on logits if ties matter. This was found after
pre-registration, so it is reported rather than changed.

**11. The ID-only and time-only sanity models output a constant** (ROC-AUC exactly 0.5). Neither feature, alone and
standardised, carried enough signal to beat the class prior, so the network learnt the base rate. On real
IEEE-CIS, expect a small lift for TransactionDT because fraud drifts over time.

### On the real IEEE-CIS data

The same protocol was run on IEEE-CIS (590,540 labelled transactions, split 70/15/15 by time): the same search,
the same 5-seed variants and ablation partners, RTD pretraining, label efficiency and sanity models. The selection
was pre-registered (`reports/ieee/preregistration.md`, a local git commit) and the sealed test was scored once.
Results are in `reports/ieee/results.md`; the site shows them under *Evidence → IEEE-CIS*. Only aggregates are
published, and no row.

**12. PR-AUC 0.465 (95% CI 0.446–0.482; day-block 0.419–0.510) against a base rate of 0.035; ROC-AUC 0.850.**
That is 13× the base rate, and far below the simulator's 0.83. The simulator was easier than real fraud: its fraud
followed rules the model could learn exactly. For calibration of expectations, the Kaggle leaderboard reported
ROC-AUC (about 0.94–0.96 at the top), not PR-AUC. That was on a random test split with heavy feature engineering
and boosted trees, and it scored the private leaderboard on later data. A plain TabTransformer on a strict
chronological split, with no target encoding and no account-level aggregation, is not comparable with that.

**13. Attention does not help the selected model here.** The selected V2 run against its partner without attention:
Δ PR-AUC −0.0085 (−0.018 to +0.001), and Δ ROC-AUC −0.015 (−0.020 to −0.009). Across 5 seeds the means still
lean towards attention (V2 +0.011, V3 +0.011, V4 +0.033 PR-AUC), so the honest summary is "a small, seed-dependent
effect that the single pre-registered comparison does not confirm". On the simulator all 20 pairs agreed. Real data
does not reproduce it.

**14. V4 (pretrained) is again the best on test** (0.497 ± 0.009 against the selected V2's 0.475 ± 0.009). Its mean
validation PR-AUC was 0.003 lower, so the frozen rule picked V2. The same thing happened on the simulator. Two
datasets in a row suggest that validation PR-AUC underrates pretraining. Whether that holds is a question for the
next pre-registration, not a reason to change this one.

**15. Pretraining pays off strongly when labels are scarce.** With 1% of labels: 0.260 → 0.353 PR-AUC. With 5%:
0.314 → 0.417 (the pretrained model with 5% of labels beats the scratch model with 25%). With 100%: 0.470 → 0.496.
This is the clearest positive result on real data.

**16. Robustness is worse with attention, on both kinds of corruption.** At 50% of tokens corrupted, the selected
model falls to 0.352 (missing) and 0.304 (noisy). The model without attention falls to 0.388 and 0.381. On the
simulator, attention was worse only under noise. The mechanism of §22.6 applies to blanking too once fields
interact this much.

**17. The shuffled-label sanity check S1 failed (PR-AUC 0.105 against 0.035), and the cause is the check.** No
label reaches training: the shuffle is a full row permutation. The shuffled model's validation ROC-AUC swung over
six epochs: 0.71, 0.56, 0.64, 0.46, 0.40, 0.41. Its output is an arbitrary direction through the data, and on
IEEE-CIS almost any direction correlates with fraud, in one sign or the other. Early stopping chose the epoch by
validation PR-AUC on the *true* labels, so it kept a favourable sign. Ruled out: novelty alone. Within rows with
no unknown tokens, the shuffled model still reaches ROC-AUC 0.64. The fix is to train S1 for a fixed number of
epochs and keep the last. It was found after the test run, so it is reported, not applied.

**18. Fraud is concentrated where identity data exists.** PR-AUC 0.659 with identity against 0.170 without; product
C 0.723 and R 0.702 against W 0.162 (W is 78% of rows). Most of the remaining difficulty is in plain web purchases
with no device data. That is where better features (account-level aggregates) would help most.

**19. Accuracy is a trap again.** 96.30% accuracy at the F1 threshold is *below* the 96.52% you would get by
calling everything legitimate. PR-AUC and alert-budget recall are the honest measures. At a 1% alert budget the
model catches 24% of fraud with 85% precision.

**20. Conformal coverage held for both classes at α = 0.20, and fell short by 3–4 points at α = 0.10**
(fraud 86.9%, legit 86.6%). With weaker separation, a third of test rows (34%) get the set {fraud, legit}, so
"uncertain", at α = 0.10. That is the honest output for a model of this strength: a reviewer queue, not a verdict.
