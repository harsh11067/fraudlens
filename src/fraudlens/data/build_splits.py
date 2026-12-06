"""Load -> join -> derive -> chronological 70/15/15 split -> seal the test set (data spec §2, §5).

Source selection: if `data/raw/ieee/train_transaction.csv` exists the real IEEE-CIS data is used;
otherwise FraudLens-Synth from `data/raw/synth/`. The chosen source is written to the manifest and
shown everywhere a number is displayed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import ARTIFACTS, DATA, ROOT
from .features import add_derived, add_velocity

SPLITS = {"train": (0.0, 0.70), "val": (0.70, 0.85), "test": (0.85, 1.0)}


def detect_source() -> str:
    return "ieee" if (DATA / "raw" / "ieee" / "train_transaction.csv").exists() else "synth"


def _read(path_noext: Path) -> pd.DataFrame:
    csv, pq = path_noext.with_suffix(".csv"), path_noext.with_suffix(".parquet")
    if pq.exists():
        return pd.read_parquet(pq)
    # Parse numerics straight to float32: the IEEE-CIS files have 400+ columns and a float64 pass
    # would peak near 4 GB. String columns are found from a sample; ids stay integer.
    sample = pd.read_csv(csv, nrows=20000, low_memory=False)
    ints = {"TransactionID", "TransactionDT", "isFraud"}
    known_str = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo",
                 *[f"M{i}" for i in range(1, 10)],
                 *[f"id{sep}{i}" for sep in ("_", "-") for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)]}
    dtypes = {c: ("int64" if c in ints else "object" if (c in known_str or sample[c].dtype == object) else "float32")
              for c in sample.columns}
    try:
        df = pd.read_csv(csv, dtype=dtypes, low_memory=False)
    except ValueError:                                      # an unexpected string column: infer, then downcast
        df = pd.read_csv(csv, low_memory=False)
        floats = df.select_dtypes("float64").columns
        df[floats] = df[floats].astype("float32")
    df.to_parquet(pq, index=False)                          # cache next to the CSV for re-runs (data/ is git-ignored)
    return df


def load_raw(source: str, part: str = "train") -> pd.DataFrame:
    base = DATA / "raw" / source
    tx = _read(base / f"{part}_transaction")
    idn = _read(base / f"{part}_identity")
    idn.columns = [c.replace("id-", "id_") for c in idn.columns]   # Kaggle test files use hyphens
    df = tx.merge(idn, on="TransactionID", how="left", validate="one_to_one")
    assert len(df) == len(tx), "join changed the row count"
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted"


def build(source: str | None = None) -> dict:
    source = source or detect_source()
    df = load_raw(source, "train")
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    assert df["TransactionID"].is_unique
    df = add_derived(df)
    df = add_velocity(df)          # past-only: uses earlier rows of the same uid / card1, never labels

    n = len(df)
    bounds = {k: (int(round(a * n)), int(round(b * n))) for k, (a, b) in SPLITS.items()}
    proc = DATA / "processed"; proc.mkdir(parents=True, exist_ok=True)
    sealed = ARTIFACTS / "sealed"; sealed.mkdir(parents=True, exist_ok=True)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": git_commit(), "source": source, "sort_key": "TransactionDT",
                "gap_days": 0, "note": "No gap between val and test: velocity features are strictly past-only "
                                       "(unit-tested), so they cannot straddle the boundary with future information."}
    for name, (lo, hi) in bounds.items():
        part = df.iloc[lo:hi]
        manifest[name] = {"rows": int(len(part)), "dt_min": int(part.TransactionDT.min()),
                          "dt_max": int(part.TransactionDT.max()), "fraud": int(part.isFraud.sum()),
                          "prevalence": round(float(part.isFraud.mean()), 6),
                          "days": round((part.TransactionDT.max() - part.TransactionDT.min()) / 86400, 1)}
        if name == "test":
            part.drop(columns="isFraud").to_parquet(sealed / "test_X.parquet", index=False)
            part[["TransactionID", "isFraud"]].to_parquet(sealed / "answer_key.parquet", index=False)
        else:
            part.to_parquet(proc / f"{name}.parquet", index=False)
    manifest["sha256"] = {"test_X": sha256(sealed / "test_X.parquet"),
                          "answer_key": sha256(sealed / "answer_key.parquet")}

    # Unlabelled pool for self-supervised pretraining (Stretch A): Kaggle's test files.
    del df, part
    gc.collect()                                            # free the labelled frame before loading the pool
    try:
        unl = load_raw(source, "test").sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
        unl = add_velocity(add_derived(unl))
        unl.to_parquet(proc / "unlabelled.parquet", index=False)
        manifest["unlabelled"] = {"rows": int(len(unl))}
    except FileNotFoundError:
        manifest["unlabelled"] = {"rows": 0}

    out = ARTIFACTS / "splits"; out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["ieee", "synth"], default=None)
    m = build(ap.parse_args().source)
    print(json.dumps({k: m[k] for k in ("source", "train", "val", "test", "unlabelled")}, indent=1))


if __name__ == "__main__":
    main()
