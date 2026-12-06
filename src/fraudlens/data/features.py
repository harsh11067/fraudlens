"""Derived features (data spec §6). Every function here is label-free and causal (past-only)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- readable-field normalisers

_DEVICE_RULES = [
    (r"sm-|samsung|gt-", "samsung"), (r"moto|xt\d", "motorola"), (r"^lg|lg-", "lg"),
    (r"huawei|hi6210|ale-|vns-", "huawei"), (r"redmi|^mi |xiaomi", "xiaomi"), (r"pixel|nexus", "google"),
    (r"ios device|iphone|ipad", "ios"), (r"macos", "macos"), (r"windows", "windows"),
    (r"trident|rv:", "ie-legacy"), (r"linux", "linux"), (r"htc", "htc"), (r"zte|blade", "zte"),
]


def device_family(s: pd.Series) -> pd.Series:
    low = s.astype("string").str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="string")
    for pat, fam in _DEVICE_RULES:
        hit = low.str.contains(pat, regex=True, na=False) & out.isna()
        out[hit] = fam
    out[low.notna() & out.isna()] = "other"
    return out


def os_family(s: pd.Series) -> pd.Series:
    """'iOS 11.2.1' -> 'iOS 11', 'Mac OS X 10_13_2' -> 'Mac OS X', 'Windows 10' -> 'Windows 10'."""
    st = s.astype("string")
    out = st.str.extract(r"^(Windows \S+|iOS \d+|Android \d+|Mac OS X|Linux|Android|Windows|func|other)", expand=False)
    return out.fillna(st.where(st.isna(), "other"))


def browser_family(s: pd.Series) -> pd.Series:
    low = s.astype("string").str.lower()
    fam = low.str.extract(r"^(mobile safari|samsung|chrome|safari|ie|edge|firefox|opera|android webview|google)", expand=False)
    return fam.fillna(low.where(low.isna(), "other"))


def normalise_email(s: pd.Series) -> pd.Series:
    st = s.astype("string").str.lower().str.strip()
    return st.replace({"gmail": "gmail.com"})


def amt_decimals(amt: pd.Series) -> pd.Series:
    """Number of decimals in the amount, capped at 3 (hypothesis: >2 = currency conversion)."""
    a = amt.to_numpy(dtype=float)
    dec = np.zeros(len(a), dtype=np.int8)
    for k in (1, 2, 3):
        dec = np.where(np.abs(np.round(a, k - 1) - a) > 1e-9, k, dec)
    return pd.Series(dec, index=amt.index)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add readable derived columns in place-safe fashion and return df."""
    df = df.copy()
    df["day"] = (df["TransactionDT"] // 86400).astype("int32")
    df["hour"] = ((df["TransactionDT"] // 3600) % 24).astype("int8")
    df["weekday"] = (df["day"] % 7).astype("int8")
    df["P_emaildomain"] = normalise_email(df["P_emaildomain"])
    df["R_emaildomain"] = normalise_email(df["R_emaildomain"])
    p, r = df["P_emaildomain"], df["R_emaildomain"]
    df["email_match"] = np.select(
        [p.notna() & r.notna() & (p == r), p.notna() & r.notna(), p.notna(), r.notna()],
        ["same", "differ", "p_only", "r_only"], "neither")
    df["amt_decimals"] = amt_decimals(df["TransactionAmt"])
    df["has_identity"] = df["id_01"].notna().astype("int8") if "id_01" in df else 0
    df["device_family"] = device_family(df["DeviceInfo"]) if "DeviceInfo" in df else pd.NA
    df["os_family"] = os_family(df["id_30"]) if "id_30" in df else pd.NA
    df["browser_family"] = browser_family(df["id_31"]) if "id_31" in df else pd.NA
    # Account proxy (slicing + velocity only; never a model input)
    d1n = (df["day"] - df["D1"]).astype("float64")
    df["D1n"] = d1n
    df["uid"] = (df["card1"].astype("string") + "_" + df["addr1"].astype("string").fillna("na") + "_"
                 + d1n.astype("Int64").astype("string").fillna("na"))
    for k in ("D4", "D10", "D15"):
        if k in df:
            df[f"{k}n"] = (df["day"] - df[k]).astype("float32")
    return df


# ---------------------------------------------------------------- past-only velocity (V3)

_BIG = 10**9   # > any TransactionDT range in seconds


def _group_windows(codes: np.ndarray, t: np.ndarray):
    """Sort by (group, time). Returns order, sorted keys, index of first row of the group,
    and index of the first row with the *same* key (so ties at the same second are excluded)."""
    order = np.lexsort((t, codes))
    key = codes[order].astype(np.int64) * _BIG + t[order].astype(np.int64)
    start = np.searchsorted(key, codes[order].astype(np.int64) * _BIG, "left")
    cur = np.searchsorted(key, key, "left")
    return order, key, start, cur


def velocity_features(df: pd.DataFrame, group_col: str, prefix: str) -> pd.DataFrame:
    """Features computed from rows of the same group that are STRICTLY earlier in time.

    Appending future rows can never change a past row's values (tested in tests/).
    """
    codes = pd.factorize(df[group_col].astype("string").fillna("<na>"))[0]
    t = df["TransactionDT"].to_numpy(np.int64)
    amt = df["TransactionAmt"].to_numpy(float)
    order, key, start, cur = _group_windows(codes, t)
    n = len(df)
    out = {}
    for name, w in (("cnt_1h", 3600), ("cnt_24h", 86400), ("cnt_7d", 7 * 86400)):
        lo = np.searchsorted(key, key - w, "left")
        out[f"{prefix}_{name}"] = (cur - np.maximum(lo, start)).astype(np.float32)
    has_prev = cur > start
    prev_key = key[np.maximum(cur - 1, 0)]
    secs = np.where(has_prev, key - prev_key, np.nan)
    out[f"{prefix}_log_secs_prev"] = np.log1p(secs).astype(np.float32)
    cs = np.concatenate([[0.0], np.cumsum(amt[order])])
    n_before = (cur - start).astype(float)
    mean_before = np.where(n_before > 0, (cs[cur] - cs[start]) / np.maximum(n_before, 1), np.nan)
    out[f"{prefix}_amt_over_mean"] = (amt[order] / mean_before).astype(np.float32)
    for col, nm in (("P_emaildomain", "n_email"), ("DeviceInfo", "n_device")):
        if col not in df:
            continue
        v = pd.factorize(df[col].astype("string").fillna("<na>"))[0][order]
        first = ~pd.DataFrame({"g": codes[order], "v": v}).duplicated().to_numpy()
        cf = np.concatenate([[0], np.cumsum(first)])
        out[f"{prefix}_{nm}_so_far"] = (cf[cur] - cf[start]).astype(np.float32)
    res = pd.DataFrame(out)
    inv = np.empty(n, dtype=np.int64); inv[order] = np.arange(n)
    return res.iloc[inv].reset_index(drop=True).set_index(df.index)


def add_velocity(df: pd.DataFrame) -> pd.DataFrame:
    v1 = velocity_features(df, "uid", "uid")
    v2 = velocity_features(df, "card1", "card1")
    return pd.concat([df, v1, v2], axis=1)


VELOCITY_COLS = [f"{p}_{n}" for p in ("uid", "card1") for n in
                 ("cnt_1h", "cnt_24h", "cnt_7d", "log_secs_prev", "amt_over_mean", "n_email_so_far", "n_device_so_far")]
