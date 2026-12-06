# 01 — Data Specification

Covers: source, join, audit, account proxy, chronological split, sealing, features, preprocessing, leakage rules.
Every number marked **(verify)** must be confirmed in `reports/data_audit.md` during P0 and corrected here.

---

## 1. Source

| Item | Value |
|---|---|
| Dataset | IEEE-CIS Fraud Detection (Vesta Corporation, Kaggle competition, 2019) |
| Files used | `train_transaction.csv`, `train_identity.csv` (labelled); `test_transaction.csv`, `test_identity.csv` (unlabelled — Kaggle submission + Stretch A pretraining only) |
| Size | train_transaction ≈ 590k rows × 394 cols; train_identity ≈ 144k rows × 41 cols **(verify)** |
| Target | `isFraud` ∈ {0,1}; prevalence ≈ 3.5% **(verify)** |
| Nature | Real, anonymised e-commerce card transactions. Most column meanings are masked (C, D, M, V, id_*) |
| Terms | Competition data, non-commercial/academic use. **Never commit or publish raw or row-level derived data.** |
| Access | `kaggle competitions download -c ieee-fraud-detection` (accept rules on the site first), or attach the dataset in a Kaggle Notebook |

### How labels were created (state this in the report)
According to the competition host's data description, a transaction is labelled fraud after a reported chargeback. Other transactions linked to the same user account, email or billing address are then labelled fraud as well. Transactions with no chargeback reported within the observation window are labelled legitimate. **(verify wording against the host's Kaggle discussion post before quoting)**

**Consequence:** labels are partly *account-level*, not purely transaction-level. A model can score well by recognising a known-bad account instead of fraud behaviour. §4 and the evaluation protocol's unseen-account slice exist because of this.

---

## 2. Join

```python
tx = pd.read_csv("train_transaction.csv")
idn = pd.read_csv("train_identity.csv")
df = tx.merge(idn, on="TransactionID", how="left", validate="one_to_one")
df["has_identity"] = df["id_01"].notna().astype("int8")   # derived flag
assert len(df) == len(tx)
```
Kaggle test identity file names its columns `id-01 … id-38` (hyphen). Rename to `id_01 …` before any use.

---

## 3. Audit checklist (P0 → `reports/data_audit.md`)

- [ ] Row and column counts; duplicate `TransactionID`s (expect 0).
- [ ] Prevalence overall, by `ProductCD`, by `has_identity`, per split.
- [ ] Missingness per column; group V columns by identical NaN pattern.
- [ ] Cardinality of each categorical; share of values seen fewer than 10 times.
- [ ] `TransactionDT` range in days; plot daily volume and daily fraud rate.
- [ ] Distribution shift train → val → test for top-20 features (PSI or KS).
- [ ] Per-feature leakage review: could this value exist **at authorisation time**? Anything that looks post-outcome is flagged and excluded.
- [ ] Label-propagation check: fraud rate among transactions of uids with ≥1 earlier fraud vs none.

---

## 4. Account proxy `uid` (evaluation slicing + velocity features)

The columns are anonymised. A widely used community hypothesis is:
- `D1` ≈ days since the card/account was first seen;
- `day − D1` is therefore constant for one account.

```python
df["day"] = df["TransactionDT"] // 86400
df["D1n"] = df["day"] - df["D1"]                      # NaN-safe
df["uid"] = (df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + df["D1n"].astype(str))
```

**Rules**
- `uid` is **not** a model input in V0–V2 (it lets the model memorise accounts).
- It is used to (a) slice evaluation into *seen-in-train* vs *unseen* accounts, and (b) build past-only velocity features in V3.
- Treat it as a hypothesis. Sanity-check it in the audit: transactions sharing a uid should have mostly consistent `P_emaildomain` and `card4`/`card6`.

---

## 5. Chronological split and sealing

Sort by `TransactionDT`. Cut by row quantiles:

| Split | Share | Used for |
|---|---|---|
| train | first 70% | fitting the model, preprocessing, vocabularies, bin edges, medians |
| val | next 15% | early stopping, model selection, hyperparameters, threshold, calibration |
| test | last 15% | **one** final evaluation, plus Verification Challenge pool |

Optional: leave a **7-day gap** between val and test (drop those rows) so velocity features can't straddle the boundary. Document whichever choice is made.

**Sealing procedure (`build_splits.py`):**
1. Write `processed/train.parquet`, `processed/val.parquet`.
2. Write `sealed/test_X.parquet` (all features, **no `isFraud`**) and `sealed/answer_key.parquet` (`TransactionID`, `isFraud`) as separate files.
3. Write `artifacts/splits/manifest.json`:
```json
{
  "created_utc": "...", "git_commit": "...",
  "sort_key": "TransactionDT",
  "train": {"rows": 0, "dt_min": 0, "dt_max": 0, "fraud": 0, "prevalence": 0.0},
  "val":   {"rows": 0, "dt_min": 0, "dt_max": 0, "fraud": 0, "prevalence": 0.0},
  "test":  {"rows": 0, "dt_min": 0, "dt_max": 0, "fraud": 0, "prevalence": 0.0},
  "sha256": {"test_X": "...", "answer_key": "..."}
}
```
4. Commit the manifest. From here on, any change to the test files changes the hash — visible in git history.

---

## 6. Features

Final list lives in `configs/features_ieee.yaml`; this section is the starting candidate set. Select by validation experiments, not by looking at test.

### 6.1 Categorical tokens (go through attention in all TabTransformer variants)

| Feature | Notes |
|---|---|
| `ProductCD` | 5 values |
| `card1` | ~13k values → map values with train count < 10 to `<RARE>` |
| `card2`, `card3`, `card5` | Numeric-coded but categorical in meaning |
| `card4`, `card6` | Network (visa/mastercard/…), type (debit/credit) |
| `addr1`, `addr2` | Billing region / country codes (masked) |
| `P_emaildomain`, `R_emaildomain` | Normalise (e.g. `gmail.com`/`gmail` → `gmail`); keep the raw version as an alternative in the ablation |
| `M1`–`M9` | T/F/NaN match flags |
| `DeviceType` | mobile/desktop/NaN |
| `DeviceInfo` | Reduce to brand/OS family (e.g. `SM-G…` → `samsung`), rare → `<RARE>` |
| `id_12`–`id_38` (categorical ones) | Browser, OS, screen resolution, proxy flags, etc. Prune by validation importance |
| **Derived** `hour` | `(TransactionDT // 3600) % 24` |
| **Derived** `weekday` | `(TransactionDT // 86400) % 7` (relative, not real weekday) |
| **Derived** `email_match` | P == R domain / P only / R only / neither |
| **Derived** `amt_decimals` | Number of decimals in `TransactionAmt` — hypothesis: >2 decimals = currency conversion. Test it, don't assume it |
| **Derived** `has_identity` | 0/1 |

Every categorical column reserves index 0 = `<MISSING>`, 1 = `<UNK/RARE>`.

### 6.2 Numeric features (concatenated after the transformer)

| Group | Handling |
|---|---|
| `TransactionAmt` | `log1p` |
| `C1`–`C14` | `log1p` (heavy-tailed counts) |
| `D1`–`D15` | Also add normalised `Dk − day` variants for D-columns that grow with time (find which in audit) |
| `V1`–`V339` | Reduce to ~50–100: group by NaN pattern, keep the one least correlated with others per correlated cluster (|ρ| > 0.9) |
| `dist1`, `dist2`, numeric `id_01`–`id_11` | Standard |

### 6.3 Bucketed numeric tokens (V2+)
For a chosen subset (start: `TransactionAmt`, `C1`, `C13`, `C14`, `D1`, `D15`, `dist1`), compute **16 quantile bins on train**. Add each as an extra categorical token (bin index, plus `<MISSING>`). The raw numeric value stays in §6.2 too. This lets attention form interactions like *high-amount × night-hour × new email domain*.

### 6.4 Past-only velocity features (V3)
Per `uid` and per `card1`, using **only rows strictly earlier in `TransactionDT`**:
- count of transactions in the previous 1h / 24h / 7d;
- seconds since the previous transaction (log);
- amount / running mean amount of that uid;
- number of distinct `P_emaildomain` / `DeviceInfo` seen so far for that uid.

Implementation: sort by time, use grouped expanding windows with `closed="left"`. **Unit test:** shuffling future rows must not change any past row's feature values.

### 6.5 Excluded from inputs
`isFraud` (target), `TransactionID` (key — only in sanity check S2), `uid` (slicing only), raw `TransactionDT` (except sanity S3 and derived hour/weekday/day features), any column flagged as post-outcome in the audit.

---

## 7. Preprocessing (all fitted on train only, saved in `preprocessor.pkl`)

| Step | Fitted object |
|---|---|
| Categorical vocabularies with min-freq 10 | `dict[col → dict[value → index]]` |
| Numeric NaN fill | train median per column + binary `is_nan` indicator for columns with >5% NaN |
| Numeric scaling | `log1p` where listed → standardise (mean/std from train), clip to ±5 |
| Bin edges for §6.3 | train quantiles |
| Feature order | saved list — the app validates against it |

`preprocess.transform(df)` must:
- never refit;
- map unseen categories to `<UNK>` and return a per-row count of unknown tokens (shown in the app);
- **raise if `isFraud` is present among model inputs**: the caller strips it, and the function asserts.

---

## 8. Leakage rules (enforced by tests in `tests/`)
1. No column derived from `isFraud`, ever (including target encoding in V0–V3).
2. Nothing fitted on val or test.
3. Velocity features are past-only (§6.4 unit test).
4. `answer_key.parquet` is opened only by `evaluate.py` and `challenge/reveal.py`. `test_no_label_leak.py` scans `src/` and `app/` imports.
5. Model selection, threshold and calibration use val only. The test is run once after pre-registration.

---

## 9. Stretch B data (India-centred, optional)
Mendeley "Multi-Dimensional Banking Dataset for Fraud Research", synthetic, CC BY 4.0 (per the dataset page — verify the licence and row counts at download). It gets its own `features_india.yaml`, its own split (chronological if timestamps exist, else group-split by customer), its own artifacts and its own results section headed "synthetic data". **Never concatenated with IEEE-CIS rows.**
