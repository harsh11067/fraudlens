"""Train-only preprocessing (data spec §7). One object, fitted once, saved as preprocessor.pkl.

transform() never refits, maps unseen categories to <UNK>, counts them per row and refuses any
frame that still contains the label.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import VELOCITY_COLS

MISSING, UNK = 0, 1
MIN_FREQ = 10
N_BINS = 16

CAT_COLS = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2",
    "P_emaildomain", "R_emaildomain", *[f"M{i}" for i in range(1, 10)],
    "DeviceType", "device_family", "os_family", "id_31", "browser_family", "id_33",
    "id_12", "id_13", "id_14", "id_15", "id_16", "id_17", "id_19", "id_20", "id_23", "id_28", "id_29",
    "id_32", "id_34", "id_35", "id_36", "id_37", "id_38",
    "hour", "weekday", "email_match", "amt_decimals", "has_identity",
]
BUCKET_COLS = ["TransactionAmt", "C1", "C13", "C14", "D1", "D15", "dist1"]          # V2+ (spec §6.3)
LOG_COLS = ["TransactionAmt", "dist1", "dist2", *[f"C{i}" for i in range(1, 15)]]
SLOG_COLS = [*[f"D{i}" for i in range(1, 16)]]
PLAIN_NUM = ["D1n", "D4n", "D10n", "D15n", *[f"id_0{i}" for i in range(1, 10)], "id_10", "id_11"]

READABLE = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
            "DeviceType", "device_family", "os_family", "browser_family", "hour", "addr1", "card1"]

FEATURE_SETS = {          # name -> (use buckets, use velocity, special)
    "base": (False, False, None),
    "v2": (True, False, None),
    "v3": (True, True, None),
    "id_only": (False, False, "TransactionID"),
    "dt_only": (False, False, "TransactionDT"),
}


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class Preprocessor:
    feature_set: str = "v2"
    cat_cols: list = field(default_factory=list)
    vocabs: dict = field(default_factory=dict)          # col -> np.ndarray of category values (index = pos + 2)
    bucket_cols: list = field(default_factory=list)
    bin_edges: dict = field(default_factory=dict)
    num_cols: list = field(default_factory=list)
    num_ops: dict = field(default_factory=dict)          # col -> 'log' | 'slog' | 'none'
    medians: dict = field(default_factory=dict)
    means: dict = field(default_factory=dict)
    stds: dict = field(default_factory=dict)
    nan_ind_cols: list = field(default_factory=list)     # deduplicated NaN indicators
    v_selected: list = field(default_factory=list)

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        assert "isFraud" not in train.columns, "drop the label before fitting"
        use_buckets, use_vel, special = FEATURE_SETS[self.feature_set]
        if special:
            self.cat_cols = []
            self.bucket_cols = [special]
            self.num_cols, self.num_ops = [special], {special: "none"}
        else:
            self.cat_cols = [c for c in CAT_COLS if c in train.columns]
            self.bucket_cols = [c for c in BUCKET_COLS if c in train.columns] if use_buckets else []
            self.v_selected = select_v_columns(train)
            cols = [c for c in LOG_COLS + SLOG_COLS + PLAIN_NUM if c in train.columns] + self.v_selected
            if use_vel:
                cols += [c for c in VELOCITY_COLS if c in train.columns]
            self.num_cols = cols
            self.num_ops = {c: "log" if c in LOG_COLS or c.endswith(("cnt_1h", "cnt_24h", "cnt_7d", "so_far", "amt_over_mean"))
                            else "slog" if (c in SLOG_COLS or c.startswith("V")) else "none" for c in cols}
        for c in self.cat_cols:
            vc = train[c].value_counts(dropna=True)
            self.vocabs[c] = vc[vc >= MIN_FREQ].index.to_numpy()
        for c in self.bucket_cols:
            x = train[c].to_numpy(float)
            x = x[~np.isnan(x)]
            edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1]))
            self.bin_edges[c] = edges
        # One column at a time: holding every numeric column in float64 at once does not fit in RAM
        # for IEEE-CIS (413k rows x ~300 columns). NaN indicators: columns with >5% NaN, deduplicated
        # by NaN pattern, in num_cols order.
        seen = set()
        for c in self.num_cols:
            x = self._num_col(train, c)
            med = np.nanmedian(x) if np.isfinite(x).any() else 0.0
            xf = np.where(np.isnan(x), med, x)
            self.medians[c], self.means[c] = float(med), float(xf.mean())
            self.stds[c] = float(xf.std() + 1e-6)
            isn = np.isnan(x)
            if isn.mean() > 0.05:
                h = hashlib.md5(np.packbits(isn).tobytes()).hexdigest()
                if h not in seen:
                    seen.add(h); self.nan_ind_cols.append(c)
        return self

    # ------------------------------------------------------------------ transform
    def _num_col(self, df: pd.DataFrame, c: str) -> np.ndarray:
        x = df[c].to_numpy(dtype=float) if c in df else np.full(len(df), np.nan)
        op = self.num_ops[c]
        if op == "log":
            x = np.log1p(np.clip(x, 0, None))
        elif op == "slog":
            x = _slog(x)
        return x

    def transform(self, df: pd.DataFrame) -> dict:
        if "isFraud" in df.columns:
            raise ValueError("isFraud must be removed before transform(): labels never enter the model")
        n = len(df)
        cats, unknown = [], np.zeros(n, dtype=np.int16)
        for c in self.cat_cols:
            if c not in df:
                cats.append(np.zeros(n, dtype=np.int64)); continue
            s = df[c]
            vocab = self.vocabs[c]
            if len(vocab) and isinstance(vocab[0], str) or s.dtype == object or str(s.dtype).startswith("string"):
                codes = pd.Categorical(s.astype("string").astype(object), categories=vocab.astype(str) if len(vocab) else []).codes
            else:
                codes = pd.Categorical(s.to_numpy(dtype=float), categories=vocab.astype(float)).codes
            isna = s.isna().to_numpy()
            idx = np.where(codes >= 0, codes + 2, np.where(isna, MISSING, UNK))
            unknown += ((codes < 0) & ~isna).astype(np.int16)
            cats.append(idx.astype(np.int64))
        for c in self.bucket_cols:
            x = df[c].to_numpy(dtype=float) if c in df else np.full(n, np.nan)
            b = np.searchsorted(self.bin_edges[c], x, side="right") + 2
            cats.append(np.where(np.isnan(x), MISSING, b).astype(np.int64))
        x_cat = np.stack(cats, 1) if cats else np.zeros((n, 0), np.int64)
        # computed in float64 per column, stored once as float32 (identical to stacking then casting)
        x_num = np.empty((n, len(self.num_cols) + len(self.nan_ind_cols)), np.float32)
        for j, c in enumerate(self.num_cols):
            x = self._num_col(df, c)
            x_num[:, j] = np.clip((np.where(np.isnan(x), self.medians[c], x) - self.means[c]) / self.stds[c], -5, 5)
        for k, c in enumerate(self.nan_ind_cols):
            x_num[:, len(self.num_cols) + k] = np.isnan(self._num_col(df, c))
        return {"x_cat": x_cat, "x_num": x_num, "n_unknown": unknown}

    # ------------------------------------------------------------------ metadata
    @property
    def token_names(self) -> list[str]:
        return list(self.cat_cols) + [f"{c}·bin" for c in self.bucket_cols]

    @property
    def vocab_sizes(self) -> list[int]:
        return [len(self.vocabs[c]) + 2 for c in self.cat_cols] + [len(self.bin_edges[c]) + 3 for c in self.bucket_cols]

    @property
    def num_names(self) -> list[str]:
        return list(self.num_cols) + [f"isnan({c})" for c in self.nan_ind_cols]

    def decode(self, col: str, idx: int):
        if idx == MISSING:
            return "<MISSING>"
        if idx == UNK:
            return "<UNK>"
        if col in self.vocabs:
            return self.vocabs[col][idx - 2]
        return f"bin {idx - 2}"

    def save(self, path: Path):
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "Preprocessor":
        return pickle.loads(Path(path).read_bytes())


def select_v_columns(train: pd.DataFrame, max_rows: int = 120_000, rho: float = 0.9) -> list[str]:
    """Group V columns by NaN pattern; within a group keep columns not |rho|>0.9-correlated with a kept one."""
    vcols = [c for c in train.columns if c.startswith("V") and c[1:].isdigit()]
    if not vcols:
        return []
    sample = train[vcols].iloc[:: max(1, len(train) // max_rows)]
    groups: dict[str, list[str]] = {}
    for c in vcols:
        h = hashlib.md5(np.packbits(sample[c].isna().to_numpy()).tobytes()).hexdigest()
        groups.setdefault(h, []).append(c)
    keep = []
    for cols in groups.values():
        sub = _slog(sample[cols].astype(float))
        corr = sub.corr().abs().fillna(0).to_numpy()
        kept_idx: list[int] = []
        # prefer columns with more unique values (more information)
        order = np.argsort(-sub.nunique().to_numpy())
        for i in order:
            if all(corr[i, j] <= rho for j in kept_idx):
                kept_idx.append(i)
        keep += [cols[i] for i in sorted(kept_idx)]
    return keep
