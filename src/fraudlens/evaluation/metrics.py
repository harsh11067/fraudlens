"""Metrics + bootstrap (evaluation protocol §2, §5)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

BUDGETS = (0.01, 0.02, 0.05)


def pr_auc(y, s):
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def roc_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def at_budget(y, s, k):
    """Flag the top-k share of rows by score: recall and precision of that alert queue."""
    n = max(1, int(round(k * len(s))))
    top = np.argpartition(-s, n - 1)[:n]
    tp = y[top].sum()
    return {"recall": float(tp / max(y.sum(), 1)), "precision": float(tp / n), "alerts": int(n)}


def at_threshold(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "accuracy": (tp + tn) / len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def bootstrap(fn, y, s, n_boot=1000, seed=0, groups=None):
    """Percentile CI. groups=None -> row bootstrap; groups=array (e.g. day) -> block bootstrap by group."""
    rng = np.random.default_rng(seed)
    vals = []
    if groups is None:
        n = len(y)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            vals.append(fn(y[i], s[i]))
    else:
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            i = np.concatenate([members[g] for g in pick])
            vals.append(fn(y[i], s[i]))
    v = np.array(vals, float)
    v = v[~np.isnan(v)]
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "std": float(v.std())}


def paired_bootstrap(fn, y, s_a, s_b, n_boot=1000, seed=0):
    """Δ = fn(A) - fn(B) on the SAME resampled rows each time."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(fn(y[i], s_a[i]) - fn(y[i], s_b[i]))
    d = np.array(d)
    return {"delta": float(fn(y, s_a) - fn(y, s_b)), "lo": float(np.percentile(d, 2.5)),
            "hi": float(np.percentile(d, 97.5)), "p_le_0": float((d <= 0).mean())}


def curve_points(y, s, n=200):
    """Down-sampled PR and ROC curves for plotting."""
    p, r, _ = precision_recall_curve(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    ip = np.unique(np.linspace(0, len(p) - 1, n).astype(int))
    ir = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"pr": [{"recall": float(r[i]), "precision": float(p[i])} for i in ip],
            "roc": [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in ir]}
