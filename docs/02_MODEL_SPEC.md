# 02 — Model Specification

Reference: Huang, Khetan, Cvitkovic, Karnin (2020), *TabTransformer: Tabular Data Modeling Using Contextual Embeddings*, arXiv:2012.06678.
The abstract's claims, which this project **tests rather than repeats**:
1. Outperforms prior deep tabular models by ≥1.0% mean AUC across 15 datasets.
2. *Matches* (not beats) tree-based ensembles in the supervised setting.
3. Semi-supervised pretraining gives an average 2.1% AUC lift.
4. Contextual embeddings are robust to missing and noisy features.

| Paper claim | Our test |
|---|---|
| Attention adds value over a plain embedding MLP | V0 vs V1/V2, paired bootstrap on sealed test |
| Robust to missing/noisy categorical features | Robustness curve: mask k% of tokens at test time, V0 vs best V |
| Pretraining helps when labels are scarce | Stretch A label-fraction experiment |
| Matches trees | Not trained here (constraint); Kaggle leaderboard gives context |

---

## 1. Architecture (V1 — faithful TabTransformer)

```
x_cat  (B, m)  int64      m categorical columns, index 0=<MISSING>, 1=<UNK>
x_num  (B, c)  float32    c preprocessed numeric columns (+ NaN indicators)

1. Column embedding    E_j : vocab_j → R^(d - d_col)      one table per column
                       C_j ∈ R^(d_col)                    learned column-identifier vector
                       token_j = [E_j(x_cat[:, j]) ‖ C_j] → (B, m, d)       d_col = d/8 (paper's "shared embedding")
2. Transformer         N × [ MultiHeadSelfAttention(h heads) → Add&Norm → FFN(d→4d→d) → Add&Norm ]
                       → contextual embeddings H         (B, m, d)
                       NOTE: attention is across COLUMNS of one row, cost O(m²·d) per row — not across rows.
3. Numeric path        LayerNorm(c) on x_num              (B, c)
4. Concat              [flatten(H) ‖ LN(x_num)]           (B, m·d + c)
5. MLP head            Linear → act → Dropout → Linear → act → Dropout → Linear(→1)
6. Output              logit (B,)  →  sigmoid → raw probability → calibrator → displayed probability
```

**Deliberate deviation:** the paper sizes the MLP as {4ℓ, 2ℓ}, where ℓ is the input size. With m ≈ 60 tokens × d = 32 plus c ≈ 150, ℓ ≈ 2,000, so a 4ℓ layer is too large for the data. We cap the hidden sizes (search space below) and document it.

### Reference implementation sketch

```python
class TabTransformer(nn.Module):
    def __init__(self, vocab_sizes, n_num, d=32, n_layers=4, n_heads=8,
                 attn_drop=0.1, ff_drop=0.1, mlp_hidden=(512, 256), mlp_drop=0.2,
                 use_transformer=True):                     # use_transformer=False → V0 ablation
        super().__init__()
        d_col = d // 8
        self.embs = nn.ModuleList([nn.Embedding(v, d - d_col) for v in vocab_sizes])
        self.col_id = nn.Parameter(torch.randn(len(vocab_sizes), d_col) * 0.02)
        self.use_transformer = use_transformer
        if use_transformer:
            layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d,
                                               dropout=ff_drop, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.num_norm = nn.LayerNorm(n_num)
        in_dim = len(vocab_sizes) * d + n_num
        layers, prev = [], in_dim
        for h in mlp_hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(mlp_drop)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def tokens(self, x_cat):
        B = x_cat.size(0)
        vals = torch.stack([e(x_cat[:, j]) for j, e in enumerate(self.embs)], dim=1)   # (B,m,d-d_col)
        cols = self.col_id.unsqueeze(0).expand(B, -1, -1)                                # (B,m,d_col)
        return torch.cat([vals, cols], dim=-1)                                           # (B,m,d)

    def forward(self, x_cat, x_num, return_attn=False):
        t = self.tokens(x_cat)
        h = self.encoder(t) if self.use_transformer else t
        z = torch.cat([h.flatten(1), self.num_norm(x_num)], dim=1)
        return self.head(z).squeeze(-1)
```

To get attention maps, use a custom encoder layer that returns `need_weights=True, average_attn_weights=False` outputs. `nn.TransformerEncoder` discards them.

**V0 ablation is the same class with `use_transformer=False`.** Same embeddings, same head, same data, same seeds. The only difference is the transformer, which is exactly what makes the comparison clean.

---

## 2. Variants

| ID | Tokens through attention | Numeric concat | Extra features | Pretraining |
|---|---|---|---|---|
| V0 | none (no transformer) | yes | — | — |
| V1 | categorical (§6.1 of data spec) | yes | — | — |
| V2 | categorical + bucketed numeric (§6.3) | yes | — | — |
| V3 | as V2 | yes | past-only velocity (§6.4) | — |
| V4 | as best of V2/V3 | yes | as base | RTD (Stretch A) |

---

## 3. Training recipe

| Setting | Value / search space |
|---|---|
| Loss | `BCEWithLogitsLoss(pos_weight=w)`, w ∈ {1, 5, 10, 27 (≈neg/pos)}; alternative: focal loss γ ∈ {1, 2} |
| Optimiser | AdamW, lr ∈ {3e-4, 1e-3}, weight_decay ∈ {1e-5, 1e-4} |
| Schedule | linear warmup 1 epoch → cosine decay |
| Batch size | 1024 (2048 if GPU memory allows) |
| Epochs | ≤ 30, early stopping on **val PR-AUC**, patience 4, keep best checkpoint |
| d / layers / heads | d ∈ {32, 64}; N ∈ {2, 4, 6}; h ∈ {4, 8} (h must divide d) |
| Dropout | attention/FFN ∈ {0.1, 0.2}; MLP ∈ {0.1, 0.3} |
| MLP hidden | {(512, 256), (1024, 512)} |
| Regularisation | grad-norm clip 1.0; optional embedding dropout 0.1 (replace token with `<UNK>` at train time — also builds robustness) |
| Sampling | no SMOTE (interpolating category IDs is meaningless); class weighting only |
| Seeds | final configs × 5 seeds {0, 1, 2, 3, 4} |
| Precision | AMP (bf16/fp16) on GPU |

**Search budget:** ~20 random configs for V2 on 1 seed, ranked by val PR-AUC. Top 2 re-run × 5 seeds. V0, V1 and V3 reuse the winning V2 hyperparameters, so comparisons isolate the architectural change. Log every run (config, git commit, val metrics, wall-clock, GPU) to `reports/runs.csv`.

**Monitoring:** train loss, val loss, val PR-AUC, val ROC-AUC per epoch; fraction of predictions > 0.5 (catches collapse to all-legit).

---

## 4. Calibration and threshold (val only)

1. Fit **temperature scaling** on val logits (one scalar). Also try isotonic regression and keep whichever gives the lower val Brier score/ECE.
2. Choose operating points on calibrated val scores:
   - `t_f1` = threshold maximising val F1 → the app's default decision;
   - `t_b1`, `t_b2`, `t_b5` = score quantiles that flag the top 1%, 2% and 5% of val transactions (alert budgets).
3. Save `threshold.json`:
```json
{"calibrator": "temperature", "T": 1.0, "t_f1": 0.0, "t_b1": 0.0, "t_b2": 0.0, "t_b5": 0.0,
 "risk_bands": {"critical": "score >= t_b1", "high": "t_b2 <= score < t_b1",
                "elevated": "t_b5 <= score < t_b2", "low": "score < t_b5"}}
```

---

## 5. Stretch A — self-supervised pretraining (Replaced Token Detection)

The paper describes MLM and RTD pretraining of the transformer. We implement **RTD** (a binary objective per column, simple and stable):

1. **Unlabeled pool:** train-split features + Kaggle `test_transaction/identity` features (~507k rows **(verify)**). **Excluded:** local val and sealed test rows, so the local evaluation stays clean.
2. For each row, replace each categorical token with probability p = 0.3 by a value sampled from that column's train marginal distribution.
3. Per-column binary heads on the contextual embeddings H predict "replaced or original". Loss = mean BCE over columns.
4. Train the embeddings + transformer for ~10–20 epochs. Save the encoder weights.
5. Fine-tune: load the encoder, attach a fresh MLP head, train on labelled data with lr × 0.3 for the encoder.

**Label-efficiency experiment:** labelled fractions {1, 5, 10, 25, 100}% of train (stratified, chronological order kept). For each fraction × {pretrained, scratch} × 3 seeds, report val and (final) test PR-AUC. Deliverable: one plot with CIs. The paper's claim predicts the biggest gap at small fractions.

---

## 6. Interpretability (claims kept honest)

| Method | Shown where | Caveat stated in UI |
|---|---|---|
| Attention maps (column × column, per layer/head, averaged) for one transaction and averaged over fraud vs legit | Investigate page, Model Lab | Attention weights are not faithful explanations (Jain & Wallace 2019) |
| **Occlusion importance**: replace column j with `<MISSING>` (or train median for numeric) → Δ calibrated probability | Investigate page (local); Model Lab (global Δ PR-AUC) | Measures model sensitivity, not causality |
| Contextual embedding map: t-SNE/UMAP of H for `P_emaildomain`, `DeviceInfo` | Model Lab | Exploratory; clustering is an observation, not proof |

Primary explanation = occlusion. Attention = secondary visual.

---

## 7. Robustness experiment
For k ∈ {0, 10, 20, 30, 50}% of categorical tokens replaced by `<MISSING>` at random on the sealed test set (3 random masks each), plot PR-AUC for V0 and the selected model. Repeat with "noisy" replacement (random valid value instead of missing). Tests paper claim 4.

---

## 8. Artifacts per run (`artifacts/models/<run_id>/`)
`model.pt` (state_dict), `config.yaml`, `preprocessor.pkl`, `calibrator.pkl`, `threshold.json`, `metrics_val.json`, `train_log.csv`, `model_card.json` (data version, split hashes, git commit, param count, training time, hardware).
