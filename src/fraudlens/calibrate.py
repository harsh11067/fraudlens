"""Calibration, operating points and conformal prediction sets — all fitted on VALIDATION only (model spec §4).

Calibrators compared by 2-fold cross-fitted Brier score on val (isotonic would win unfairly if scored
on the rows it was fitted on): temperature (1 param), Platt (2 params), isotonic.

Conformal (extension beyond the plan): Mondrian / label-conditional split conformal on the raw logit.
Because calibrators are monotone, the sets depend only on logit ranks, so they do not inherit the
calibrator's fit. Guarantee: P(true class ∈ set | class) ≥ 1-α under exchangeability; our test set is
later in time, so we *measure* coverage on the sealed test instead of assuming it.
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score, precision_recall_curve


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def _nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


@dataclass
class Calibrator:
    kind: str = "temperature"
    T: float = 1.0
    a: float = 1.0
    b: float = 0.0
    iso: IsotonicRegression | None = None

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.kind == "temperature":
            r = minimize_scalar(lambda lt: _nll(sigmoid(logits / math.exp(lt)), y), bounds=(-3, 3), method="bounded")
            self.T = float(math.exp(r.x))
        elif self.kind == "platt":
            r = minimize(lambda w: _nll(sigmoid(w[0] * logits + w[1]), y), x0=[1.0, 0.0], method="L-BFGS-B")
            self.a, self.b = map(float, r.x)
        else:
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1 - 1e-5).fit(logits, y)
        return self

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=float)
        if self.kind == "temperature":
            return sigmoid(logits / self.T)
        if self.kind == "platt":
            return sigmoid(self.a * logits + self.b)
        return self.iso.predict(logits)

    def describe(self) -> dict:
        return {"kind": self.kind, "T": self.T, "a": self.a, "b": self.b}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 12) -> list[dict]:
    """Quantile-binned reliability diagram (equal counts: fraud lives in a thin tail)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    return [{"pred": float(p[idx == b].mean()), "obs": float(y[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(len(edges) - 1) if (idx == b).any()]


def choose_calibrator(logits: np.ndarray, y: np.ndarray) -> tuple[Calibrator, dict]:
    n = len(y)
    halves = [np.arange(n) < n // 2, np.arange(n) >= n // 2]          # chronological halves of val
    scores = {}
    for kind in ("temperature", "platt", "isotonic"):
        briers = []
        for i in (0, 1):
            fit_m, ev_m = halves[i], halves[1 - i]
            c = Calibrator(kind).fit(logits[fit_m], y[fit_m])
            briers.append(np.mean((c(logits[ev_m]) - y[ev_m]) ** 2))
        scores[kind] = float(np.mean(briers))
    best = min(scores, key=scores.get)
    return Calibrator(best).fit(logits, y), scores


def operating_points(p: np.ndarray, y: np.ndarray) -> dict:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    t_f1 = float(thr[np.argmax(f1)])
    q = lambda k: float(np.quantile(p, 1 - k))  # noqa: E731
    return {"t_f1": t_f1, "val_f1_at_t_f1": float(f1_score(y, p >= t_f1)), "t_b1": q(0.01), "t_b2": q(0.02), "t_b5": q(0.05)}


def conformal_thresholds(logits: np.ndarray, y: np.ndarray, alpha: float = 0.1) -> dict:
    """Label-conditional split conformal on the raw logit.
    fraud ∈ set  ⇔ logit ≥ q_fraud     (q_fraud: ⌊α(n1+1)⌋-th smallest fraud logit)
    legit ∈ set  ⇔ logit ≤ q_legit     (q_legit: ⌈(1-α)(n0+1)⌉-th smallest legit logit)"""
    f, l = np.sort(logits[y == 1]), np.sort(logits[y == 0])
    k1 = max(int(math.floor(alpha * (len(f) + 1))) - 1, 0)
    k0 = min(int(math.ceil((1 - alpha) * (len(l) + 1))) - 1, len(l) - 1)
    return {"alpha": alpha, "q_fraud_logit": float(f[k1]), "q_legit_logit": float(l[k0]),
            "n_cal_fraud": int(len(f)), "n_cal_legit": int(len(l))}


def conformal_set(logits: np.ndarray, conf: dict) -> np.ndarray:
    """0 = {legit}, 1 = {fraud}, 2 = {legit, fraud} (uncertain → human review), 3 = ∅ (outlier)."""
    has_f = logits >= conf["q_fraud_logit"]
    has_l = logits <= conf["q_legit_logit"]
    return np.select([has_f & has_l, has_f, has_l], [2, 1, 0], 3)


def fit_all(run_dir: Path, y_val: np.ndarray) -> dict:
    logits = np.load(run_dir / "val_logits.npy").astype(float)
    cal, scores = choose_calibrator(logits, y_val)
    p = cal(logits)
    ops = operating_points(p, y_val)
    conf = {f"{a:.2f}": conformal_thresholds(logits, y_val, a) for a in (0.05, 0.10, 0.20)}
    out = {"calibrator": cal.describe(), "calibrator_cv_brier": scores, **ops,
           "risk_bands": {"critical": "score >= t_b1", "high": "t_b2 <= score < t_b1",
                          "elevated": "t_b5 <= score < t_b2", "low": "score < t_b5"},
           "val_brier": float(np.mean((p - y_val) ** 2)), "val_ece": ece(p, y_val),
           "conformal": conf, "conformal_default_alpha": "0.10"}
    (run_dir / "calibrator.pkl").write_bytes(pickle.dumps(cal))
    (run_dir / "threshold.json").write_text(json.dumps(out, indent=2))
    return out


def band_of(p: np.ndarray, th: dict) -> np.ndarray:
    return np.select([p >= th["t_b1"], p >= th["t_b2"], p >= th["t_b5"]], ["critical", "high", "elevated"], "low")
