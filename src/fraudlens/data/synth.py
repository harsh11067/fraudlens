"""FraudLens-Synth: a schema-faithful stand-in for IEEE-CIS.

Why this exists
---------------
The real IEEE-CIS data needs a Kaggle login plus acceptance of the competition rules,
and its terms forbid redistributing row-level data. This simulator lets the whole
pipeline, the tests and a public demo run without the licensed rows. It produces the
same files, column names, dtypes, NaN structure and the same *kinds* of signal:

* accounts with persistent card / address / email / device attributes (the `uid` proxy
  card1 + addr1 + (day - D1) is constant per account, exactly as hypothesised for IEEE-CIS);
* label propagation: after a chargeback, *other* transactions of the same account are
  labelled fraud too, so some signal is "known bad account" (entity leakage);
* four fraud mechanisms — account takeover, card testing, device-sharing fraud rings
  (contextual: an email domain is only risky together with product / device / card),
  and bust-out — plus missed chargebacks (label noise) and risky-looking legit users;
* time drift: fraud rings appear and die, so the sealed (latest) period contains rings
  never seen in training.

Every number produced from this data is labelled SYNTH in reports and in the app.
Nothing here is tuned on model results: the generative rules were written first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import DATA

LABELLED_DAYS = 182
TOTAL_DAYS = 242            # days 182..242 become the unlabelled "Kaggle test" pool
START_ID = 2_987_000
DT0 = 86_400                # IEEE-CIS TransactionDT starts at 86400

EMAILS = {   # domain: (population weight, prior "risk" used only by engineered V-features)
    "gmail.com": (38.0, 0.3), "yahoo.com": (17.0, 0.2), "hotmail.com": (8.0, 0.5),
    "anonymous.com": (6.5, 0.6), "aol.com": (5.0, 0.2), "comcast.net": (1.4, 0.1),
    "icloud.com": (1.2, 0.3), "outlook.com": (1.0, 0.8), "msn.com": (0.8, 0.2),
    "att.net": (0.7, 0.1), "live.com": (0.6, 0.4), "sbcglobal.net": (0.6, 0.1),
    "verizon.net": (0.5, 0.1), "ymail.com": (0.4, 0.3), "bellsouth.net": (0.4, 0.1),
    "yahoo.com.mx": (0.3, 0.4), "me.com": (0.3, 0.2), "cox.net": (0.3, 0.1),
    "optonline.net": (0.2, 0.1), "charter.net": (0.2, 0.1), "gmail": (0.2, 0.4),
    "hotmail.es": (0.1, 0.5), "mail.com": (0.15, 0.9), "protonmail.com": (0.05, 1.0),
    "outlook.es": (0.08, 0.8), "aim.com": (0.08, 0.3),
}
EMAIL_NAMES = np.array(list(EMAILS))
EMAIL_W = np.array([v[0] for v in EMAILS.values()]); EMAIL_W /= EMAIL_W.sum()
EMAIL_RISK = np.array([v[1] for v in EMAILS.values()])
FRAUD_EMAIL_W = np.array([{"gmail.com": 22, "hotmail.com": 14, "anonymous.com": 10, "yahoo.com": 10,
                           "outlook.com": 12, "mail.com": 6, "protonmail.com": 4, "aol.com": 3,
                           "hotmail.es": 2, "outlook.es": 3, "icloud.com": 3, "live.com": 3,
                           "gmail": 3, "yahoo.com.mx": 5}.get(e, 0.2) for e in EMAIL_NAMES], float)
FRAUD_EMAIL_W /= FRAUD_EMAIL_W.sum()

# Device fingerprints: (DeviceType, DeviceInfo, id_30 OS, id_31 browser, id_33 screen, legit w, fraud w)
FINGERPRINTS = [
    ("mobile", "iOS Device", "iOS 11.2.1", "mobile safari 11.0", "2208x1242", 9, 3),
    ("mobile", "iOS Device", "iOS 11.1.2", "mobile safari 11.0", "1334x750", 8, 2),
    ("mobile", "iOS Device", "iOS 11.3.0", "mobile safari generic", "2436x1125", 5, 1),
    ("mobile", "iOS Device", "iOS 10.3.3", "mobile safari 10.0", "1136x640", 2, 2),
    ("desktop", "Windows", "Windows 10", "chrome 63.0", "1920x1080", 12, 4),
    ("desktop", "Windows", "Windows 10", "chrome 64.0", "1366x768", 7, 3),
    ("desktop", "Windows", "Windows 10", "edge 16.0", "1920x1080", 4, 1),
    ("desktop", "Windows", "Windows 7", "chrome 63.0", "1366x768", 5, 6),
    ("desktop", "Windows", "Windows 7", "ie 11.0 for desktop", "1600x900", 3, 2),
    ("desktop", "Windows", "Windows 8.1", "firefox 57.0", "1920x1080", 2, 3),
    ("desktop", "Trident/7.0", "Windows 7", "ie 11.0 for desktop", "1366x768", 3, 1),
    ("desktop", "rv:11.0", "Windows 7", "ie 11.0 for desktop", "1024x768", 1, 3),
    ("desktop", "MacOS", "Mac OS X 10_13_2", "safari generic", "2880x1800", 5, 1),
    ("desktop", "MacOS", "Mac OS X 10_12_6", "chrome 63.0", "1440x900", 4, 1),
    ("desktop", "Linux", "Linux", "firefox 58.0", "1920x1080", 0.5, 5),
    ("desktop", "Linux", "Linux", "chrome 65.0", "1280x1024", 0.3, 4),
    ("mobile", "SM-G930V Build/NRD90M", "Android 7.0", "chrome 63.0 for android", "1920x1080", 3, 2),
    ("mobile", "SM-G955U Build/NRD90M", "Android 7.0", "samsung browser 6.2", "2220x1080", 2, 2),
    ("mobile", "SM-J700M Build/MMB29K", "Android 6.0.1", "chrome 63.0 for android", "1280x720", 1, 4),
    ("mobile", "Moto G (5) Build/NPP25.137-82", "Android 7.0", "chrome 63.0 for android", "1920x1080", 1.5, 3),
    ("mobile", "Moto E (4) Plus Build/NMA26.42-69", "Android 7.1.1", "chrome 64.0 for android", "1280x720", 1, 4),
    ("mobile", "LG-H872 Build/NRD90U", "Android 7.0", "chrome 63.0 for android", "2560x1440", 1, 2),
    ("mobile", "HUAWEI VNS-L23 Build/HUAWEIVNS-L23", "Android 6.0", "chrome 62.0 for android", "1280x720", 0.6, 3),
    ("mobile", "Redmi Note 4 Build/MMB29M", "Android 6.0", "chrome generic for android", "1920x1080", 0.4, 4),
    ("mobile", None, "Android", "chrome generic for android", "855x480", 0.4, 5),
    ("desktop", None, None, "chrome 63.0", None, 2, 3),
]
FP = pd.DataFrame(FINGERPRINTS, columns=["DeviceType", "DeviceInfo", "id_30", "id_31", "id_33", "w_legit", "w_fraud"])
FP_W_LEGIT = (FP.w_legit / FP.w_legit.sum()).to_numpy()
FP_W_FRAUD = (FP.w_fraud / FP.w_fraud.sum()).to_numpy()

PRODUCTS = np.array(["W", "C", "H", "R", "S"])


def _zipf_pool(rng, n_values, size, a=1.15, offset=1000, span=17000):
    values = rng.choice(np.arange(offset, offset + span), n_values, replace=False)
    w = 1.0 / np.arange(1, n_values + 1) ** a
    return values[rng.choice(n_values, size, p=w / w.sum())]


def _season(days):
    """Daily volume multiplier: weekly cycle + a holiday bump around days 20-40."""
    d = np.asarray(days, float)
    return 1.0 + 0.12 * np.sin(2 * np.pi * d / 7) + 0.55 * np.exp(-0.5 * ((d - 30) / 7) ** 2)


def _sample_days(rng, lo, hi):
    """Sample one fractional day per row in [lo, hi) with seasonal weighting (inverse CDF on a grid)."""
    grid = np.arange(TOTAL_DAYS + 1)
    cdf = np.concatenate([[0], np.cumsum(_season(grid[:-1]))])
    clo, chi = np.interp(lo, grid, cdf), np.interp(hi, grid, cdf)
    return np.interp(rng.uniform(clo, chi), cdf, grid)


class _Accounts:
    """Column store of account attributes. kind: 0 legit, 1 card tester, 2 ring member, 3 bust-out."""

    def __init__(self):
        self.cols: dict[str, list[np.ndarray]] = {}

    def add(self, **arrays):
        for k, v in arrays.items():
            self.cols.setdefault(k, []).append(np.asarray(v))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({k: np.concatenate(v) for k, v in self.cols.items()})


def simulate(n_legit: int = 96_000, seed: int = 7) -> tuple:
    """Return (train_tx, train_identity, test_tx, test_identity, hidden_test_labels, mechanism_summary)."""
    rng = np.random.default_rng(seed)
    A = _Accounts()
    scale = n_legit / 96_000          # fraud populations scale with the legit population

    # ------------------------------------------------------------------ legit accounts
    n = n_legit
    app = rng.random(n) < 0.27                                    # identity-capturing channel
    foreign = rng.random(n) < 0.045
    start = np.where(rng.random(n) < 0.72, -rng.uniform(0, 640, n), rng.uniform(0, TOTAL_DAYS - 5, n))
    end = np.where(rng.random(n) < 0.15, rng.uniform(np.maximum(start, 0) + 5, TOTAL_DAYS + 30), TOTAL_DAYS)
    rate = rng.lognormal(np.log(0.028), 0.85, n)
    A.add(kind=np.zeros(n, int), app=app, foreign=foreign, start=start, end=end, rate=rate,
          card1=_zipf_pool(rng, 9000, n), card6=np.where(rng.random(n) < 0.745, "debit", "credit"),
          card3=np.where(foreign, 185.0, np.where(rng.random(n) < 0.03, rng.choice([144.0, 146.0, 117.0], n), 150.0)),
          addr1=np.where(foreign & (rng.random(n) < 0.8), np.nan, _zipf_pool(rng, 300, n, 1.0, 100, 440).astype(float)),
          email=np.where(rng.random(n) < 0.15, -1, rng.choice(len(EMAIL_NAMES), n, p=EMAIL_W)),
          fp=np.where(app, rng.choice(len(FP), n, p=FP_W_LEGIT), -1),
          hour_peak=rng.normal(14.5, 3.2, n) % 24, hour_sd=rng.uniform(1.5, 4.0, n),
          amt_scale=rng.lognormal(np.log(55), 0.8, n), ring=np.full(n, -1),
          n_addr=1 + rng.poisson(0.25, n))

    # ------------------------------------------------------------------ card testers
    n_ct = max(20, round(1350 * scale))
    wave = rng.random(n_ct) < 0.3
    ct_start = np.where(wave, rng.uniform(120, 150, n_ct), rng.uniform(0, TOTAL_DAYS - 1, n_ct))
    ct_app = rng.random(n_ct) < 0.4
    ct_foreign = rng.random(n_ct) < 0.25
    A.add(kind=np.ones(n_ct, int), app=ct_app, foreign=ct_foreign, start=ct_start - rng.uniform(0, 2, n_ct),
          end=ct_start + 1, rate=np.zeros(n_ct), card1=_zipf_pool(rng, 9000, n_ct),
          card6=np.where(rng.random(n_ct) < 0.62, "credit", "debit"),
          card3=np.where(ct_foreign, 185.0, 150.0),
          addr1=np.where(rng.random(n_ct) < 0.35, np.nan, _zipf_pool(rng, 300, n_ct, 1.0, 100, 440).astype(float)),
          email=rng.choice(len(EMAIL_NAMES), n_ct, p=FRAUD_EMAIL_W),
          fp=np.where(ct_app, rng.choice(len(FP), n_ct, p=FP_W_FRAUD), -1),
          hour_peak=rng.uniform(0, 24, n_ct), hour_sd=rng.uniform(1, 6, n_ct),
          amt_scale=rng.lognormal(np.log(260), 0.6, n_ct), ring=np.full(n_ct, -1),
          n_addr=1 + rng.poisson(2.0, n_ct))

    # ------------------------------------------------------------------ fraud rings (device sharing)
    n_rings = max(2, round(34 * scale))
    ring_rows = []
    for r in range(n_rings):
        size = int(rng.integers(10, 45))
        r_start = rng.uniform(0, TOTAL_DAYS - 15)
        r_dur = rng.uniform(15, 55)
        fps = rng.choice(len(FP), int(rng.integers(1, 4)), p=FP_W_FRAUD)
        doms = rng.choice(len(EMAIL_NAMES), int(rng.integers(1, 3)), p=FRAUD_EMAIL_W)
        addrs = np.append(_zipf_pool(rng, 300, 3, 1.0, 100, 440).astype(float), np.nan)
        is_foreign = rng.random() < 0.55
        ring_rows.append(dict(
            kind=np.full(size, 2), app=np.ones(size, bool), foreign=np.full(size, is_foreign),
            start=r_start + rng.uniform(0, r_dur * 0.5, size) - rng.uniform(0, 5, size),
            end=np.full(size, min(r_start + r_dur, TOTAL_DAYS)), rate=rng.uniform(0.15, 0.5, size),
            card1=_zipf_pool(rng, 9000, size), card6=np.where(rng.random(size) < 0.8, "credit", "debit"),
            card3=np.full(size, 185.0 if is_foreign else 150.0),
            addr1=rng.choice(addrs, size), email=rng.choice(doms, size), fp=rng.choice(fps, size),
            hour_peak=np.full(size, rng.uniform(0, 24)), hour_sd=np.full(size, 2.5),
            amt_scale=np.full(size, rng.lognormal(np.log(110), 0.4)), ring=np.full(size, r),
            n_addr=rng.integers(3, 18, size)))
    for rr in ring_rows:
        A.add(**rr)

    # ------------------------------------------------------------------ bust-out (synthetic identities)
    n_bo = max(10, round(520 * scale))
    bo_start = rng.uniform(0, TOTAL_DAYS - 30, n_bo)
    bo_app = rng.random(n_bo) < 0.35
    A.add(kind=np.full(n_bo, 3), app=bo_app, foreign=np.zeros(n_bo, bool), start=bo_start,
          end=np.minimum(bo_start + rng.uniform(20, 60, n_bo), TOTAL_DAYS), rate=rng.uniform(0.08, 0.2, n_bo),
          card1=_zipf_pool(rng, 9000, n_bo), card6=np.where(rng.random(n_bo) < 0.7, "credit", "debit"),
          card3=np.full(n_bo, 150.0), addr1=_zipf_pool(rng, 300, n_bo, 1.0, 100, 440).astype(float),
          email=rng.choice(len(EMAIL_NAMES), n_bo, p=FRAUD_EMAIL_W),
          fp=np.where(bo_app, rng.choice(len(FP), n_bo, p=FP_W_FRAUD), -1),
          hour_peak=rng.normal(15, 4, n_bo) % 24, hour_sd=rng.uniform(1.5, 4, n_bo),
          amt_scale=rng.lognormal(np.log(45), 0.5, n_bo), ring=np.full(n_bo, -1),
          n_addr=1 + rng.poisson(0.8, n_bo))

    acc = A.frame()
    na = len(acc)
    acc["card2"] = np.where(rng.random(na) < 0.015, np.nan, 100 + (acc.card1 * 7919) % 500).astype(float)
    acc["card5"] = np.where(rng.random(na) < 0.007, np.nan,
                            rng.choice([226, 224, 166, 102, 117, 138, 195, 137, 126, 219, 229, 162, 150],
                                       na, p=[.5, .14, .1, .05, .04, .035, .03, .025, .02, .02, .015, .015, .01]))
    net = (acc.card1 * 2654435761) % 1000 / 1000.0
    acc["card4"] = np.select([net < 0.65, net < 0.972, net < 0.987], ["visa", "mastercard", "american express"], "discover")
    acc.loc[acc.foreign, "addr2"] = rng.choice([60.0, 96.0, 65.0, 32.0], int(acc.foreign.sum()))
    acc.loc[~acc.foreign, "addr2"] = 87.0
    acc.loc[acc.addr1.isna(), "addr2"] = np.nan
    acc["prior_txn"] = np.where(acc.start < 0, rng.poisson(np.maximum(-acc.start, 0) * acc.rate), 0)
    acc["new_phone_day"] = np.where(acc.app & (acc.kind == 0) & (rng.random(na) < 0.05), rng.uniform(0, TOTAL_DAYS, na), np.inf)
    # product preference by channel
    pref = np.zeros((na, 5))
    pref[~acc.app] = [0.9, 0.0, 0.035, 0.045, 0.02]
    pref[acc.app] = [0.06, 0.42, 0.21, 0.2, 0.11]
    pref[acc.kind == 2] = [0.2, 0.7, 0.04, 0.03, 0.03]
    pref[acc.kind == 1] = np.where(acc.app[acc.kind == 1].to_numpy()[:, None], [0.2, 0.75, 0.0, 0.0, 0.05], [0.95, 0.0, 0.0, 0.0, 0.05])

    # ------------------------------------------------------------------ events
    ev = []
    # legit + ring + bust-out "normal phase": Poisson in active window
    active_lo = np.maximum(acc.start.to_numpy(), 0)
    active_hi = acc.end.to_numpy()
    mask = acc.kind.isin([0, 2, 3]).to_numpy()
    lam = np.where(mask, acc.rate * np.maximum(active_hi - active_lo, 0), 0)
    lam = np.where(acc.kind == 3, np.minimum(lam, 8), lam)
    cnt = rng.poisson(lam)
    cnt = np.where((acc.kind == 2) & (cnt == 0), 1, cnt)
    a_idx = np.repeat(np.arange(na), cnt)
    ev.append(pd.DataFrame({"a": a_idx, "day": _sample_days(rng, active_lo[a_idx], active_hi[a_idx]), "phase": 0}))

    # card testing: k tiny tests within minutes, then 1-3 cash-outs within hours
    ct = np.flatnonzero(acc.kind == 1)
    k_test = rng.integers(2, 9, len(ct)); k_cash = rng.integers(1, 4, len(ct))
    t0 = acc.end.to_numpy()[ct] - 1 + rng.uniform(0, 0.95, len(ct))
    a1 = np.repeat(ct, k_test)
    off1 = np.concatenate([np.cumsum(rng.exponential(3 / 1440, k)) for k in k_test])
    a2 = np.repeat(ct, k_cash)
    off2 = np.concatenate([0.01 + np.cumsum(rng.exponential(2 / 24, k)) for k in k_cash])
    base1 = np.repeat(t0, k_test); base2 = np.repeat(t0, k_cash) + np.repeat([o.max() for o in np.split(off1, np.cumsum(k_test)[:-1])], k_cash)
    ev.append(pd.DataFrame({"a": a1, "day": base1 + off1, "phase": 1}))
    ev.append(pd.DataFrame({"a": a2, "day": base2 + off2, "phase": 2}))

    # bust-out: 3-6 large purchases in ~2 days at the end of the window
    bo = np.flatnonzero(acc.kind == 3)
    k_bo = rng.integers(3, 7, len(bo))
    abo = np.repeat(bo, k_bo)
    ev.append(pd.DataFrame({"a": abo, "day": np.repeat(acc.end.to_numpy()[bo], k_bo) - rng.uniform(0, 2, len(abo)), "phase": 3}))

    # account takeover bursts on 2.2% of legit accounts
    legit = np.flatnonzero((acc.kind == 0) & (acc.end > np.maximum(acc.start, 0) + 3))
    ato = rng.choice(legit, int(0.013 * len(legit)), replace=False)
    tc = rng.uniform(np.maximum(acc.start.to_numpy()[ato], 0), np.minimum(acc.end.to_numpy()[ato], TOTAL_DAYS) - 0.5)
    k_ato = 2 + rng.poisson(3, len(ato))
    aato = np.repeat(ato, k_ato)
    ev.append(pd.DataFrame({"a": aato, "day": np.repeat(tc, k_ato) + rng.uniform(0, 3, len(aato)), "phase": 4}))
    ato_time = pd.Series(tc, index=ato)

    ev = pd.concat(ev, ignore_index=True)
    ev = ev[(ev.day >= 0) & (ev.day < TOTAL_DAYS)].reset_index(drop=True)
    a = ev.a.to_numpy()
    kind = acc.kind.to_numpy()[a]
    m = len(ev)

    # time of day: account's circadian habit; fraud phases more uniform/night; ATO in fraudster's clock
    hp = acc.hour_peak.to_numpy()[a]; hs = acc.hour_sd.to_numpy()[a]
    hour = (hp + rng.normal(0, 1, m) * hs) % 24
    hour = np.where(rng.random(m) < 0.06, rng.uniform(0, 24, m), hour)
    night = (rng.uniform(-3, 6, m)) % 24
    hour = np.where(ev.phase.isin([1, 2, 4]) & (rng.random(m) < 0.65), night, hour)
    ev["day"] = np.floor(ev.day) + hour / 24.0
    ev = ev[ev.day < TOTAL_DAYS]
    ev = ev.sort_values("day", kind="mergesort").reset_index(drop=True)
    a = ev.a.to_numpy(); m = len(ev); kind = acc.kind.to_numpy()[a]; phase = ev.phase.to_numpy()

    # product
    p = pref[a]
    u = rng.random(m)[:, None]
    prod_idx = (u > np.cumsum(p, 1)).sum(1).clip(0, 4)
    prod_idx = np.where(phase == 4, np.where(acc.app.to_numpy()[a], rng.choice([0, 1], m, p=[.35, .65]), 0), prod_idx)
    prod = PRODUCTS[prod_idx]

    # amount
    scale = acc.amt_scale.to_numpy()[a]
    prod_mult = np.array([1.0, 0.45, 1.1, 2.4, 0.9])[prod_idx]
    amt = scale * prod_mult * rng.lognormal(0, 0.55, m)
    amt = np.where(phase == 1, rng.uniform(0.3, 6.0, m), amt)
    amt = np.where(phase == 2, scale * rng.lognormal(0, 0.5, m), amt)
    amt = np.where(phase == 3, scale * rng.uniform(5, 14, m), amt)
    amt = np.where(phase == 4, scale * rng.uniform(2.5, 9, m), amt)
    gift = (kind == 0) & (rng.random(m) < 0.012)                  # legit big-ticket purchases
    amt = np.where(gift, amt * rng.uniform(4, 10, m), amt)
    is_h = prod == "H"
    amt = np.where(is_h, np.round(amt / 25) * 25 + 25, amt)       # H products: round prices
    foreign_tx = acc.foreign.to_numpy()[a]
    amt = np.where(foreign_tx & (rng.random(m) < 0.85), np.round(amt * 1.137, 3), np.round(amt, 2))
    amt = np.where(phase == 1, np.round(amt, 3), amt)
    amt = np.clip(amt, 0.25, 32000)

    # identity presence and device fingerprint (ATO uses the fraudster's device)
    has_id = acc.app.to_numpy()[a] & (prod != "W") | ((prod == "W") & (rng.random(m) < 0.03))
    fp = acc.fp.to_numpy()[a].copy()
    fp = np.where((fp < 0) & has_id, rng.choice(len(FP), m, p=FP_W_LEGIT), fp)
    newphone = ev.day.to_numpy() > acc.new_phone_day.to_numpy()[a]
    fp = np.where(newphone, (fp + 1 + (a % 7)) % len(FP), fp)
    fp = np.where(phase == 4, rng.choice(len(FP), m, p=FP_W_FRAUD), fp)
    fp = np.where(has_id, fp, -1)

    # emails: P = account email; R = recipient email (mostly for C/H/R/S, mismatches on ATO)
    p_email = acc.email.to_numpy()[a].copy()
    r_email = np.where((prod != "W") & (rng.random(m) < 0.75), p_email, -1)
    r_email = np.where((prod != "W") & (rng.random(m) < 0.06), rng.choice(len(EMAIL_NAMES), m, p=EMAIL_W), r_email)
    r_email = np.where(phase == 4, rng.choice(len(EMAIL_NAMES), m, p=FRAUD_EMAIL_W), r_email)
    # Contextual signal: legit users of anonymous/outlook domains are mostly web (W) desktop shoppers;
    # ring members use them on app channels with foreign cards. The domain alone is weak evidence.

    # ------------------------------------------------------------------ labels
    true_fraud = (kind == 1) | ((kind == 2)) | ((kind == 3) & (phase == 3)) | (phase == 4)
    label = true_fraud & (rng.random(m) > np.where(kind == 2, 0.12, 0.07))      # missed chargebacks
    # propagation: other transactions of a charged-back account get labelled fraud
    days = ev.day.to_numpy()
    bo_prop = (kind == 3) & (phase == 0) & (rng.random(m) < 0.7)
    tc_row = ato_time.reindex(a).to_numpy()
    ato_prop = (phase == 0) & ~np.isnan(tc_row) & (days > tc_row) & (days < tc_row + 45) & (rng.random(m) < 0.6)
    label = label | bo_prop | ato_prop
    # a sprinkle of mislabelled legit rows (friendly fraud / disputes)
    label = label | ((kind == 0) & (rng.random(m) < 0.0025))

    # ------------------------------------------------------------------ assemble IEEE-CIS columns
    df = pd.DataFrame({"TransactionID": START_ID + np.arange(m), "isFraud": label.astype("int8")})
    df["TransactionDT"] = (DT0 + days * 86400).astype(np.int64)
    df["TransactionAmt"] = amt
    df["ProductCD"] = prod
    for c in ["card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2"]:
        df[c] = acc[c].to_numpy()[a]
    df.loc[rng.random(m) < 0.003, "card4"] = None
    df.loc[rng.random(m) < 0.003, "card6"] = None
    # dist1: billing->shipping distance; present mostly for W; large on ATO and for travellers
    traveller = (kind == 0) & (rng.random(m) < 0.03)
    dist1 = rng.lognormal(np.log(8), 1.1, m)
    dist1 = np.where(phase == 4, rng.lognormal(np.log(400), 1.0, m), dist1)
    dist1 = np.where(traveller | (kind == 1), rng.lognormal(np.log(250), 1.2, m), dist1)
    df["dist1"] = np.where((prod == "W") & (rng.random(m) < 0.75) & (df.addr1.notna()), np.round(dist1), np.nan)
    df["dist2"] = np.where(df.dist1.isna() & (rng.random(m) < 0.1), np.round(rng.lognormal(np.log(30), 1.5, m)), np.nan)
    df["P_emaildomain"] = np.where(p_email >= 0, EMAIL_NAMES[np.maximum(p_email, 0)], None)
    df["R_emaildomain"] = np.where(r_email >= 0, EMAIL_NAMES[np.maximum(r_email, 0)], None)

    # per-account running state (past + current), used to build C and D columns
    g = pd.Series(a)
    txn_idx = g.groupby(a).cumcount().to_numpy()
    prev_day = pd.Series(days).groupby(a).shift(1).to_numpy()
    prior = acc.prior_txn.to_numpy()[a]
    n_addr = acc.n_addr.to_numpy()[a] + (phase == 4)
    fp_key = pd.Series(np.where(fp >= 0, fp * 1000 + acc.ring.to_numpy()[a] % 1000, -1))
    # how many distinct accounts have used this exact device so far (ring devices are shared)
    first_use = ~pd.DataFrame({"f": fp_key, "a": a}).duplicated()
    dev_share = first_use.groupby(fp_key).cumsum().to_numpy()
    dev_share = np.where(acc.ring.to_numpy()[a] >= 0, dev_share, rng.poisson(1.2, m) + 1)
    dev_share = np.where(fp >= 0, dev_share, 0)

    hist = prior + txn_idx
    C = {}
    C["C1"] = n_addr + rng.poisson(0.2, m)
    C["C2"] = C["C1"] + rng.poisson(0.3, m)
    C["C3"] = (rng.random(m) < 0.005).astype(int)
    C["C4"] = np.where(fp >= 0, 1 + (dev_share > 3) * rng.poisson(2, m), 0)
    C["C5"] = np.where(fp >= 0, 0, np.floor(hist * rng.uniform(0, 0.3, m)))
    C["C6"] = np.floor(1 + hist * rng.uniform(0.3, 0.8, m))
    C["C7"] = np.where(fp >= 0, C["C4"] - (rng.random(m) < 0.3), 0).clip(0)
    C["C8"] = np.where(fp >= 0, C["C4"] + rng.poisson(0.3, m), 0)
    C["C9"] = np.where(prod == "W", np.floor(1 + hist * rng.uniform(0.2, 0.7, m)), 0)
    C["C10"] = C["C8"] + rng.poisson(0.1, m) * (fp >= 0)
    C["C11"] = C["C1"] + rng.poisson(0.1, m)
    C["C12"] = np.where(fp >= 0, C["C7"], 0)
    C["C13"] = np.floor(1 + hist * rng.uniform(0.6, 1.4, m))
    C["C14"] = np.floor(1 + C["C13"] * rng.uniform(0.2, 0.6, m))
    for k, v in C.items():
        df[k] = np.asarray(v, float)

    acct_age = np.maximum(days - acc.start.to_numpy()[a], 0)
    D = {}
    D["D1"] = np.floor(acct_age)
    D["D2"] = np.where(D["D1"] > 0, D["D1"], np.nan)
    D["D3"] = np.floor(days - prev_day)
    D["D4"] = np.where(rng.random(m) < 0.28, np.nan, np.floor(acct_age * rng.uniform(0.6, 1.0, m)))
    for k in ["D5", "D6", "D7", "D12", "D13", "D14"]:
        D[k] = np.where(has_id & (rng.random(m) < 0.25), np.floor(rng.exponential(30, m)), np.nan)
    D["D8"] = np.where(has_id, D["D3"] + rng.random(m), np.nan)
    D["D9"] = np.where(has_id, np.round(D["D8"] % 1, 6), np.nan)
    D["D10"] = np.where(rng.random(m) < 0.12, np.nan, np.floor(acct_age * rng.uniform(0.5, 1.0, m)))
    D["D11"] = np.where(prod == "W", np.floor(acct_age * rng.uniform(0.7, 1.0, m)), np.nan)
    D["D15"] = np.where(rng.random(m) < 0.15, np.nan, np.floor(acct_age * rng.uniform(0.8, 1.0, m)))
    for k in [f"D{i}" for i in range(1, 16)]:
        df[k] = D[k]
    df.loc[rng.random(m) < 0.002, "D1"] = np.nan

    # M flags: name/address match checks (mostly for W); fraud fails them more often
    fail = np.where(true_fraud, 0.45, 0.12)
    tf = lambda pfail: np.where(rng.random(m) < pfail, "F", "T")  # noqa: E731
    w_row = prod == "W"
    df["M1"] = np.where(w_row & (rng.random(m) < 0.55), "T", None)
    df["M2"] = np.where(df.M1.notna(), tf(fail * 0.6), None)
    df["M3"] = np.where(df.M1.notna(), tf(fail), None)
    df["M4"] = np.where((prod == "C") | (w_row & (rng.random(m) < 0.4)),
                        np.where(true_fraud & (rng.random(m) < 0.5), "M2", rng.choice(["M0", "M1", "M2"], m, p=[.6, .25, .15])), None)
    for k, pf in [("M5", 0.45), ("M6", 0.55), ("M7", 0.85), ("M8", 0.65), ("M9", 0.15)]:
        base = np.where(true_fraud, min(pf + 0.25, 0.95), pf)
        df[k] = np.where(w_row & (rng.random(m) < 0.7), tf(base), None)

    # V features: Vesta-style engineered columns built from latent, label-free quantities
    order = np.lexsort((days, a))                                   # rows grouped by account, then time
    key = a[order] * 1000.0 + days[order]
    vel_sorted = np.arange(m) - np.searchsorted(key, key - 1.0) + 1  # this account's txns in the last 24h
    vel_1d = np.empty(m); vel_1d[order] = vel_sorted
    amt_ratio = amt / scale
    email_risk = np.where(p_email >= 0, EMAIL_RISK[np.maximum(p_email, 0)], 0.4)
    latents = {
        "new": np.exp(-acct_age / 30),
        "vel": vel_1d / 5.0,
        "amt": np.log1p(amt_ratio),
        "dev": np.log1p(dev_share),
        "eml": email_risk * (prod != "W") + 0.3 * email_risk,
        "adr": np.log1p(n_addr),
    }
    groups = [  # (columns, presence mask, latent)
        (range(1, 12), w_row & df.M1.notna().to_numpy(), "adr"),
        (range(12, 35), rng.random(m) > 0.13, "vel"),
        (range(35, 53), has_id, "dev"),
        (range(53, 75), rng.random(m) > 0.05, "amt"),
        (range(75, 95), (prod != "W") | (rng.random(m) < 0.3), "new"),
        (range(95, 115), rng.random(m) > 0.02, "eml"),
    ]
    vcols = {}
    for cols, present, lat in groups:
        base = latents[lat]
        for j in cols:
            kind_j = j % 4
            noise = rng.normal(0, 0.25 + 0.5 * (kind_j == 3), m)
            val = base * (1 + 0.15 * (j % 3)) + noise
            if kind_j == 3:                                  # pure-noise column
                val = rng.normal(0, 1, m)
            val = np.round(np.maximum(val * 3, 0)) if j % 2 else np.round(val, 4)
            vcols[f"V{j}"] = np.where(present, val, np.nan).astype("float32")

    df = pd.concat([df, pd.DataFrame(vcols)], axis=1)
    mech = np.select([phase == 4, kind == 1, kind == 2, kind == 3], ["account_takeover", "card_testing", "fraud_ring", "bust_out"], "legit")
    lab_rows = days < LABELLED_DAYS
    summary = pd.crosstab(mech[lab_rows], label[lab_rows])

    # ------------------------------------------------------------------ identity table
    id_rows = np.flatnonzero(fp >= 0)
    f = FP.iloc[fp[id_rows]].reset_index(drop=True)
    k = len(id_rows)
    ring_row = acc.ring.to_numpy()[a][id_rows] >= 0
    tf_id = true_fraud[id_rows]
    ident = pd.DataFrame({"TransactionID": df.TransactionID.to_numpy()[id_rows]})
    ident["id_01"] = -5.0 * np.where(ring_row, rng.integers(2, 8, k), rng.choice([0, 0, 0, 1, 1, 2, 4], k))
    ident["id_02"] = np.round(rng.lognormal(np.log(120_000), 1.0, k))
    ident["id_03"] = np.where(rng.random(k) < 0.55, np.nan, rng.choice([0.0, 1.0, 3.0], k, p=[.9, .07, .03]))
    ident["id_04"] = np.where(ident.id_03.isna(), np.nan, 0.0)
    ident["id_05"] = np.where(rng.random(k) < 0.05, np.nan, rng.poisson(1.5, k) - (tf_id * rng.poisson(1, k)))
    ident["id_06"] = np.where(ident.id_05.isna(), np.nan, -rng.poisson(np.where(tf_id, 6, 3), k))
    for c in ["id_07", "id_08"]:
        ident[c] = np.where(rng.random(k) < 0.96, np.nan, rng.normal(0, 10, k).round())
    ident["id_09"] = np.where(ident.id_03.isna(), np.nan, 0.0)
    ident["id_10"] = np.where(ident.id_03.isna(), np.nan, 0.0)
    ident["id_11"] = np.where(rng.random(k) < 0.02, np.nan, np.where(rng.random(k) < 0.93, 100.0, rng.uniform(90, 100, k).round(2)))
    known = (dev_share[id_rows] <= 2) & ~tf_id
    ident["id_12"] = np.where(known | (rng.random(k) < 0.3), "NotFound", "Found")
    ident["id_13"] = np.where(rng.random(k) < 0.1, np.nan, rng.choice([49.0, 64.0, 52.0, 33.0], k))
    ident["id_14"] = np.where(rng.random(k) < 0.45, np.nan, rng.choice([-300.0, -360.0, -480.0, -420.0, 60.0, 0.0], k, p=[.4, .25, .2, .1, .03, .02]))
    ident["id_15"] = np.where(tf_id & (rng.random(k) < 0.5), "New", rng.choice(["Found", "New", "Unknown"], k, p=[.6, .3, .1]))
    ident["id_16"] = np.where(rng.random(k) < 0.1, None, np.where(ident.id_12 == "Found", "Found", "NotFound"))
    ident["id_17"] = np.where(rng.random(k) < 0.03, np.nan, rng.choice([166.0, 225.0, 102.0, 159.0], k, p=[.75, .15, .05, .05]))
    ident["id_18"] = np.where(rng.random(k) < 0.7, np.nan, rng.choice([15.0, 13.0, 12.0], k))
    ident["id_19"] = np.where(rng.random(k) < 0.03, np.nan, rng.integers(100, 671, k).astype(float))
    ident["id_20"] = np.where(rng.random(k) < 0.03, np.nan, rng.integers(100, 661, k).astype(float))
    ident["id_21"] = np.nan; ident["id_22"] = np.nan
    ident["id_23"] = np.where(rng.random(k) < np.where(ring_row, 0.25, 0.02),
                              rng.choice(["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS", "IP_PROXY:HIDDEN"], k), None)
    ident["id_24"] = np.nan; ident["id_25"] = np.nan; ident["id_26"] = np.nan
    ident["id_27"] = np.where(ident.id_23.notna(), "Found", None)
    ident["id_28"] = np.where(ident.id_15 == "New", "New", "Found")
    ident["id_29"] = np.where(ident.id_12 == "Found", "Found", "NotFound")
    ident["id_30"] = f.id_30.to_numpy()
    ident["id_31"] = f.id_31.to_numpy()
    ident["id_32"] = np.where(f.DeviceType.to_numpy() == "mobile", 32.0, rng.choice([24.0, 32.0], k))
    ident["id_33"] = f.id_33.to_numpy()
    ident["id_34"] = np.where(rng.random(k) < 0.4, None, rng.choice(["match_status:2", "match_status:1", "match_status:0"], k, p=[.8, .15, .05]))
    for c, p_t in [("id_35", 0.55), ("id_36", 0.05), ("id_37", 0.8), ("id_38", 0.48)]:
        ident[c] = np.where(rng.random(k) < p_t, "T", "F")
    ident["DeviceType"] = f.DeviceType.to_numpy()
    ident["DeviceInfo"] = f.DeviceInfo.to_numpy()

    # ------------------------------------------------------------------ split into "Kaggle" files
    lab = df.TransactionDT < DT0 + LABELLED_DAYS * 86400
    train_tx = df[lab].reset_index(drop=True)
    test_tx = df[~lab].drop(columns="isFraud").reset_index(drop=True)
    hidden = df.loc[~lab, ["TransactionID", "isFraud"]].reset_index(drop=True)
    train_id = ident[ident.TransactionID.isin(train_tx.TransactionID)].reset_index(drop=True)
    test_id = ident[ident.TransactionID.isin(test_tx.TransactionID)].reset_index(drop=True)
    test_id.columns = [c.replace("id_", "id-") for c in test_id.columns]       # Kaggle quirk, on purpose
    return train_tx, train_id, test_tx, test_id, hidden, summary


def main():
    ap = argparse.ArgumentParser(description="Generate FraudLens-Synth (IEEE-CIS schema replica).")
    ap.add_argument("--out", default=str(DATA / "raw" / "synth"))
    ap.add_argument("--accounts", type=int, default=96_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tr, tri, te, tei, hidden, summary = simulate(args.accounts, args.seed)
    print(summary)
    tr.to_parquet(out / "train_transaction.parquet", index=False)
    tri.to_parquet(out / "train_identity.parquet", index=False)
    te.to_parquet(out / "test_transaction.parquet", index=False)
    tei.to_parquet(out / "test_identity.parquet", index=False)
    hidden.to_parquet(out / "_hidden_test_labels.parquet", index=False)   # never read by the pipeline
    print(f"train {len(tr):,} rows, fraud {tr.isFraud.mean():.3%}, identity {len(tri):,}; "
          f"unlabelled test {len(te):,} rows")


if __name__ == "__main__":
    main()
