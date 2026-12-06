"""FraudLens server: JSON API for the web app + serves the built front-end (web/dist).

Run:  python -m fraudlens.server.app   (or `make serve`)  ->  http://127.0.0.1:8000
Fully offline: no external calls, fonts are bundled with the front-end.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import queue
import threading
import time
import uuid
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import ARTIFACTS, DATA, REPORTS, ROOT
from ..challenge import reveal as rv
from ..challenge.commit_log import Session, canonical, leaf, merkle_levels, merkle_proof, verify_proof
from ..evaluation.metrics import at_budget, at_threshold, bootstrap, pr_auc, roc_auc
from ..predict import DEVICE_PRESETS, EDITABLE, INPUT_FIELDS, FraudLens, load_input, load_selected
from ..train import TrainConfig, train_run

app = FastAPI(title="FraudLens", version="0.4.0")
WEB = REPORTS / "web"
DIST = next((d for d in (ROOT / "web" / "dist", ROOT / "public") if (d / "index.html").exists()), ROOT / "web" / "dist")
READABLE = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType",
            "DeviceInfo", "id_30", "id_31", "hour", "addr1", "dist1", "card1", "C1", "C13", "D1", "M4", "M6"]


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else round(float(v), 4)
    return v


# ---------------------------------------------------------------- shared state

@lru_cache(maxsize=1)
def lens() -> FraudLens:
    return load_selected()


@lru_cache(maxsize=1)
def input_lens() -> FraudLens:
    """Scores typed-in transactions (Input lab). Same as lens() unless FRAUDLENS_INPUT_RUN_DIR is set."""
    import os
    return lens() if not os.environ.get("FRAUDLENS_INPUT_RUN_DIR") else load_input()


@lru_cache(maxsize=1)
def test_pool() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "sealed" / "test_X.parquet").set_index("TransactionID", drop=False)


@lru_cache(maxsize=1)
def val_pool() -> pd.DataFrame:
    return pd.read_parquet(DATA / "processed" / "val.parquet").set_index("TransactionID", drop=False)


def _source_dir(source: str | None) -> Path:
    """'' = the active pipeline's reports/; a name = an archived result set in reports/<name>/ (aggregates only)."""
    if not source:
        return REPORTS
    d = REPORTS / source
    if not source.isidentifier() or not (d / "results.json").exists():
        raise HTTPException(404, f"no result set called {source!r}")
    return d


@lru_cache(maxsize=4)
def _results_in(d: Path) -> dict:
    p = d / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


def results() -> dict:
    return _results_in(REPORTS)


def sources() -> list[dict]:
    """Result sets this server can show: the active one, then archived ones (reports/<name>/results.json)."""
    out = []
    for key, d in [("", REPORTS)] + [(p.name, p) for p in sorted(REPORTS.iterdir()) if p.is_dir() and (p / "results.json").exists()]:
        r = _results_in(d)
        if r:
            out.append({"key": key, "source": r.get("source"), "test_rows": r.get("data", {}).get("test", {}).get("rows"),
                        "row_level": key == "" and (WEB / "val_points.bin").exists()})
    return out


def session(token: str | None) -> Session:
    """The server keeps no sessions: the log arrives with each request as a signed token."""
    try:
        return Session.from_token(token)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except Exception:
        raise HTTPException(400, "malformed session token")


def get_row(split: str, tid: int) -> pd.DataFrame:
    pool = test_pool() if split == "test" else val_pool()
    if tid not in pool.index:
        raise HTTPException(404, f"TransactionID {tid} is not in the {split} pool")
    return pool.loc[[tid]].drop(columns="isFraud", errors="ignore").reset_index(drop=True)


def readable(row: pd.DataFrame) -> dict:
    r = row.iloc[0]
    out = {k: _clean(r.get(k)) for k in READABLE if k in row.columns or k == "hour"}
    out["hour"] = int((int(r["TransactionDT"]) // 3600) % 24)
    out["day"] = round(float(r["TransactionDT"]) / 86400, 3)
    out["TransactionID"] = int(r["TransactionID"])
    return out


# ---------------------------------------------------------------- meta & results

@app.get("/api/meta")
def meta():
    L = lens()
    card = json.loads((L.run_dir / "model_card.json").read_text())
    man = json.loads((ARTIFACTS / "splits" / "manifest.json").read_text())
    return {"run_id": L.run_id, "variant": L.cfg.variant, "config": json.loads((L.run_dir / "config.json").read_text()),
            "card": card, "source": man["source"], "manifest": man, "threshold": L.th, "tokens": L.pp.token_names,
            "n_numeric": len(L.pp.num_names), "editable": EDITABLE, "input_model": _input_meta(), "sources": sources(),
            "live_training": _live_training(),
            "preregistration": (REPORTS / "preregistration.md").read_text() if (REPORTS / "preregistration.md").exists() else None}


def _input_meta() -> dict:
    IL = input_lens()
    tpl = IL.template or {}
    return {"run_id": IL.run_id, "variant": IL.cfg.variant, "feature_set": IL.cfg.feature_set,
            "source": tpl.get("source"), "history_fields": IL.cfg.feature_set == "v3", "available": bool(tpl)}


def _live_training() -> bool:
    import os
    return os.environ.get("FRAUDLENS_LIVE_TRAINING", "1") != "0" and (DATA / "processed" / "arrays").exists()


@app.get("/api/results")
def get_results(source: str = ""):
    d = _source_dir(source)
    r = _results_in(d)
    if not r:
        raise HTTPException(404, "no results yet: run `make evaluate`")
    exp_p, pre_p = d / "experiments.json", d / "preregistration.md"
    exp = json.loads(exp_p.read_text()) if exp_p.exists() else {}
    return {**r, "experiments": {k: exp[k] for k in ("search", "winner_hp", "summary") if k in exp},
            "preregistration": pre_p.read_text() if pre_p.exists() else None, "source_key": source}


@app.get("/api/sources")
def get_sources():
    return sources()


@app.get("/api/web/{name}")
def web_file(name: str, source: str = ""):
    base = WEB if not source else _source_dir(source) / "web"
    p = base / name
    if not p.exists() or p.parent != base:
        raise HTTPException(404, name)
    return FileResponse(p, media_type="application/octet-stream" if name.endswith(".bin") else "application/json",
                        headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------- score CSV

@app.post("/api/score")
async def score_csv(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as e:
        raise HTTPException(400, f"could not read CSV: {e}")
    if df.empty:
        raise HTTPException(400, "the file has no rows")
    L = lens()
    report = {"rows": int(len(df)), "columns": int(df.shape[1]), "labels_withheld": False}
    labels = None
    if "isFraud" in df.columns:
        labels = df.pop("isFraud").to_numpy()
        report["labels_withheld"] = True
    required = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card1"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(422, {"message": "This file is not in IEEE-CIS transaction format.", "missing": missing})
    df.columns = [c.replace("id-", "id_") for c in df.columns]
    expected = set(L.pp.cat_cols) | set(L.pp.num_cols) | {"TransactionDT", "DeviceInfo", "id_30", "id_31", "id_01"}
    derived = {"hour", "weekday", "email_match", "amt_decimals", "has_identity", "device_family", "os_family",
               "browser_family", "D1n", "D4n", "D10n", "D15n"}
    report["missing_model_columns"] = sorted(c for c in expected - derived - set(df.columns) if not c.startswith(("uid_", "card1_")))[:60]
    known = expected | derived | {"TransactionID", "uid"}
    report["ignored_columns"] = sorted(c for c in df.columns if c not in known and not c.startswith("V"))[:60]
    amt = pd.to_numeric(df["TransactionAmt"], errors="coerce")
    bad = (amt.isna() | (amt <= 0)).to_numpy() | df["TransactionID"].duplicated().to_numpy()
    report["rejected_rows"] = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    if labels is not None:
        labels = labels[~bad]
    for c in ("DeviceInfo", "id_30", "id_31", "id_01", "P_emaildomain", "R_emaildomain", "D1", "addr1", "card1"):
        if c not in df.columns:
            df[c] = np.nan
    scored = L.score(df)
    report["band_counts"] = scored["band"].value_counts().to_dict()
    report["unknown_tokens_mean"] = float(scored["n_unknown_tokens"].mean())
    report["identity_missing_share"] = float((scored["warnings"].str.contains("no identity")).mean())
    if labels is not None:
        y, p = labels.astype(int), scored["prob"].to_numpy()
        report["metrics"] = {"pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "fraud": int(y.sum()),
                             "pr_auc_ci": bootstrap(pr_auc, y, p, 300) if 0 < y.sum() < len(y) else None,
                             "at_t_f1": at_threshold(y, p, L.th["t_f1"]), "budget_2": at_budget(y, p, 0.02),
                             "small_sample_warning": bool(y.sum() < 30)}
    top = scored.sort_values("prob", ascending=False).head(500)
    return {"report": report, "rows": json.loads(top.to_json(orient="records")), "run_id": L.run_id}


# ---------------------------------------------------------------- verification challenge

class NewSession(BaseModel):
    pass


@app.post("/api/challenge/session")
def new_session():
    s = Session()
    return {"session_id": s.id, "token": s.token()}


class Draw(BaseModel):
    session_id: str | None = None
    seed: int
    mode: str = "enriched"
    index: int = 0


@app.post("/api/challenge/draw")
def draw(d: Draw):
    ids = rv.sample_ids(d.seed, max(d.index + 1, 24), d.mode)
    tid = ids[d.index % len(ids)]
    row = get_row("test", tid)
    return {"TransactionID": tid, "features": readable(row), "mode": d.mode,
            "note": "fraud-enriched draw: about half of these are fraud" if d.mode == "enriched" else "uniform draw"}


class Commit(BaseModel):
    token: str
    TransactionID: int
    seed: int
    human_guess: str | None = None        # "fraud" | "legit" | None
    human_confidence: float | None = None


@app.post("/api/challenge/commit")
def commit(c: Commit):
    s = session(c.token)
    if c.TransactionID in rv.revealed_ids(s):
        raise HTTPException(409, "this transaction's answer was already revealed in this session: draw another one")
    L = lens()
    sc = L.score(get_row("test", c.TransactionID)).iloc[0]
    rec = {"TransactionID": c.TransactionID, "seed": c.seed, "prob": round(float(sc.prob), 8), "decision": sc.decision,
           "band": sc.band, "conformal_set": sc.conformal_set, "human_guess": c.human_guess,
           "human_confidence": c.human_confidence, "run_id": L.run_id}
    out = s.commit(rec)
    return {**out, "token": s.token()}


class Reveal(BaseModel):
    token: str
    commit_hash: str


@app.post("/api/challenge/reveal")
def do_reveal(r: Reveal):
    s = session(r.token)
    try:
        res = rv.reveal(s, r.commit_hash)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    return {**res, "scoreboard": scoreboard(s), "token": s.token()}


def scoreboard(s: Session) -> dict:
    commits = {e["commit_hash"]: e["record"] for e in s.entries() if e["type"] == "commit"}
    rows = []
    for e in s.entries():
        if e["type"] == "reveal" and e["commit_hash"] in commits:
            rec = commits[e["commit_hash"]]
            y = e["isFraud"]
            rows.append({"y": y, "model": int(rec["decision"] == "flag"), "p": rec["prob"],
                         "human": None if rec["human_guess"] is None else int(rec["human_guess"] == "fraud"),
                         "hc": rec.get("human_confidence")})
    n = len(rows)
    out = {"revealed": n, "model_correct": sum(r["model"] == r["y"] for r in rows)}
    hum = [r for r in rows if r["human"] is not None]
    out["human_answered"] = len(hum)
    out["human_correct"] = sum(r["human"] == r["y"] for r in hum)
    out["model_correct_on_human_rows"] = sum(r["model"] == r["y"] for r in hum)
    out["model_brier"] = float(np.mean([(r["p"] - r["y"]) ** 2 for r in rows])) if rows else None
    hb = [((r["hc"] if r["human"] else 1 - r["hc"]) - r["y"]) ** 2 for r in hum if r["hc"] is not None]
    out["human_brier"] = float(np.mean(hb)) if hb else None
    cm = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r in rows:
        cm[("t" if r["model"] == r["y"] else "f") + ("p" if r["model"] else "n")] += 1
    out["confusion"] = cm
    return out


class Batch(BaseModel):
    token: str
    seed: int
    n: int = 2000
    sampling: str = "random"


@lru_cache(maxsize=8)
def _batch(seed: int, n: int, sampling: str) -> dict:
    """A batch is fully determined by (seed, n, sampling): recomputing it must reproduce the committed root."""
    ids = rv.sample_ids(seed, n, sampling)
    sc = lens().score(test_pool().loc[ids].reset_index(drop=True))
    probs = sc["prob"].to_numpy()
    levels = merkle_levels([leaf(t, p) for t, p in zip(ids, probs)])
    return {"ids": ids, "probs": probs, "levels": levels, "flagged": int((sc["decision"] == "flag").sum())}


def _committed_batch(s: Session, root: str, probs: list[float]) -> dict:
    """Rebuild a committed batch from the probabilities the client kept, checked against the signed root.

    Nothing is re-scored: a model run on a different CPU can differ in the last bits, which would change every
    leaf hash. The ids are recomputed from (seed, n, sampling); the probabilities must hash to the committed root."""
    e = next((e for e in s.entries() if e["type"] == "batch_commit" and e["root"] == root), None)
    if e is None:
        raise HTTPException(403, "batch root was not committed in this session")
    ids = rv.sample_ids(int(e["seed"]), int(e["n_requested"]), e["sampling"])
    if len(probs) != len(ids):
        raise HTTPException(400, f"expected {len(ids)} probabilities, got {len(probs)}")
    levels = merkle_levels([leaf(t, p) for t, p in zip(ids, probs)])
    if levels[-1][0] != root:
        raise HTTPException(409, "these probabilities do not hash to the committed root")
    return {"ids": ids, "probs": np.asarray(probs, dtype=float), "levels": levels, "sampling": e["sampling"]}


@app.post("/api/challenge/batch")
def batch_commit(b: Batch):
    if not 50 <= b.n <= 20000:
        raise HTTPException(400, "n must be between 50 and 20,000")
    if b.sampling not in ("random", "stratified", "enriched"):
        raise HTTPException(400, "sampling must be random, stratified or enriched")
    s = session(b.token)
    B = _batch(b.seed, b.n, b.sampling)
    root = B["levels"][-1][0]
    s.append({"type": "batch_commit", "root": root, "n": len(B["ids"]), "n_requested": b.n, "seed": b.seed,
              "sampling": b.sampling, "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    hist, _ = np.histogram(B["probs"], bins=20, range=(0, 1))
    return {"root": root, "n": len(B["ids"]), "flagged": B["flagged"], "prob_histogram": hist.tolist(),
            "depth": len(B["levels"]) - 1, "sampling": b.sampling, "token": s.token(),
            "probs": B["probs"].tolist()}      # the client keeps these and sends them back to open the key


class BatchReveal(BaseModel):
    token: str
    root: str
    probs: list[float]


@app.post("/api/challenge/batch/reveal")
def batch_reveal(b: BatchReveal):
    s = session(b.token)
    B = _committed_batch(s, b.root, b.probs)
    try:
        y = rv.reveal_batch(s, b.root, B["ids"]).astype(int)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    p = B["probs"]
    L = lens()
    live = {"pr_auc": pr_auc(y, p), "roc_auc": roc_auc(y, p), "fraud": int(y.sum()), "n": int(len(y)),
            "prevalence": float(y.mean()), "at_t_f1": at_threshold(y, p, L.th["t_f1"]), "budget_2": at_budget(y, p, 0.02),
            "pr_auc_ci": bootstrap(pr_auc, y, p, 400) if 0 < y.sum() < len(y) else None}
    off = results().get("main", {})
    comparison = None
    if off and B["sampling"] in ("random", "stratified"):
        ci = off["pr_auc_ci"]
        comparison = {"offline_pr_auc": off["pr_auc"], "offline_ci": ci, "offline_recall_t_f1": off["at_t_f1"]["recall"],
                      "offline_precision_t_f1": off["at_t_f1"]["precision"],
                      "live_inside_live_ci_of_offline": bool(live["pr_auc_ci"] and live["pr_auc_ci"]["lo"] <= off["pr_auc"] <= live["pr_auc_ci"]["hi"])}
    if comparison:
        note = None
    elif B["sampling"] == "enriched":
        note = "Enriched sampling changes prevalence, so PR-AUC is not comparable with the offline report (ROC-AUC is)."
    else:
        note = "The offline report does not exist yet. Run `make evaluate`, then repeat the batch to compare."
    return {"live": live, "offline": comparison, "note": note, "token": s.token()}


class ProofReq(BaseModel):
    token: str
    root: str
    TransactionID: int
    probs: list[float]


@app.post("/api/challenge/proof")
def proof(r: ProofReq):
    B = _committed_batch(session(r.token), r.root, r.probs)
    if r.TransactionID not in B["ids"]:
        raise HTTPException(404, "not in batch")
    i = B["ids"].index(r.TransactionID)
    lf = leaf(r.TransactionID, float(B["probs"][i]))
    pr = merkle_proof(B["levels"], i)
    return {"TransactionID": r.TransactionID, "prob": float(B["probs"][i]), "leaf": lf, "proof": pr, "root": r.root,
            "verified": verify_proof(lf, pr, r.root)}


class TokenOnly(BaseModel):
    token: str


@app.post("/api/challenge/log")
def download_log(t: TokenOnly):
    s = session(t.token)
    body = "\n".join(canonical(e) for e in s.entries())
    footer = canonical({"type": "salt_disclosure", "session": s.id, "salt": s.salt, "verification": s.verify_all(),
                        "how_to_verify": "sha256(canonical_json(record) + salt) == commit_hash for every commit"})
    return Response(body + "\n" + footer + "\n", media_type="application/x-ndjson",
                    headers={"Content-Disposition": f'attachment; filename="fraudlens_challenge_{s.id}.jsonl"'})


@app.get("/api/challenge/blind/{seed}/{which}")
def blind(seed: int, which: str, n: int = 500, mode: str = "stratified"):
    key = rv.blind_key(seed, n, mode)
    if which == "rows":
        rows = test_pool().loc[key["TransactionID"]].reset_index(drop=True)
        raw_cols = [c for c in rows.columns if not c.startswith(("uid", "card1_cnt", "card1_log", "card1_amt", "card1_n"))]
        body = rows[raw_cols].to_csv(index=False)
        fn = f"challenge_rows_seed{seed}.csv"
    elif which == "key":
        body, fn = key.to_csv(index=False), f"answer_key_seed{seed}.csv"
    else:
        raise HTTPException(404)
    return Response(body, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{fn}"'})


# ---------------------------------------------------------------- investigate & what-if

class RowRef(BaseModel):
    split: str = "val"
    TransactionID: int | None = None
    fields: dict | None = None             # a typed-in transaction (Input lab) instead of a stored one
    edits: dict = {}
    token: str | None = None              # challenge session: unlocks labels of rows revealed in it


def _subject(ref: RowRef) -> tuple[FraudLens, pd.DataFrame]:
    if ref.fields is not None:
        L = input_lens()
        try:
            return L, L.row_from_fields(ref.fields)
        except ValueError as e:
            raise HTTPException(422, str(e))
    if ref.TransactionID is None:
        raise HTTPException(422, "give a TransactionID or the fields of a transaction")
    return lens(), get_row(ref.split, ref.TransactionID)


def _label_if_allowed(ref: RowRef):
    if ref.fields is not None or ref.edits:
        return None                      # hypothetical: there is no label
    if ref.split == "val":
        return int(val_pool().loc[ref.TransactionID, "isFraud"])
    if ref.token and ref.TransactionID in rv.revealed_ids(session(ref.token)):
        return int(rv._key().loc[ref.TransactionID])
    return None          # sealed and not revealed in this session: never shown


@app.on_event("startup")
def _warm_up():
    """Load the model, the pools and the CUDA kernels in the background so the first visitor's click is fast."""
    def go():
        try:
            pool = val_pool()
            test_pool()
            row = get_row("val", int(pool["TransactionID"].iloc[0]))
            lens().explain(row)
            lens().surface(row, np.array([10.0, 100.0]), np.array([3, 15]))
            IL = input_lens()
            if IL.template:
                IL.explain(IL.row_from_fields({"TransactionAmt": 50, "ProductCD": "W"}))
        except Exception as e:                                   # never block startup on a warm-up failure
            print("warm-up skipped:", e)
    threading.Thread(target=go, daemon=True).start()


@app.post("/api/explain")
def explain(ref: RowRef):
    L, row = _subject(ref)
    if ref.edits:
        row = L.apply_edits(row, ref.edits)
    ex = L.explain(row)
    return {**ex, "features": readable(row), "label": _label_if_allowed(ref), "tokens_names": L.pp.token_names,
            "hypothetical": bool(ref.edits) or ref.fields is not None, "run_id": L.run_id,
            "n_unknown_tokens": int(L.tensors(L.prepare(row)[0])["n_unknown"][0])}


@app.post("/api/whatif")
def whatif(ref: RowRef):
    L, row = _subject(ref)
    return L.whatif(row, ref.edits)


@app.post("/api/surface")
def surface(ref: RowRef):
    L, row = _subject(ref)
    amounts = np.round(np.logspace(0, np.log10(5000), 40), 2)
    hours = np.arange(24)
    grid = L.surface(row, amounts, hours, ref.edits)
    return {"amounts": amounts.tolist(), "hours": hours.tolist(), "prob": np.round(grid, 5).tolist(),
            "threshold": L.th["t_f1"], "origin": readable(row), "hypothetical": True}


@app.post("/api/counterfactual")
def counterfactual(ref: RowRef):
    L, row = _subject(ref)
    return L.counterfactual(row)


@app.get("/api/featured")
def featured():
    p = WEB / "featured.json"
    return json.loads(p.read_text()) if p.exists() else {}


@app.get("/api/options")
def options():
    pp = lens().pp
    return {c: [str(v) for v in pp.vocabs.get(c, [])[:12]] for c in ("ProductCD", "card4", "card6", "P_emaildomain",
                                                                     "R_emaildomain", "DeviceType")} | {
        "DeviceInfo": ["Windows", "iOS Device", "MacOS", "SM-G930V Build/NRD90M", "Moto G (5) Build/NPP25.137-82", "Linux", "rv:11.0"]}


@app.get("/api/input/options")
def input_options():
    """Choices for the Input lab, from the vocabulary of the model that scores typed-in transactions."""
    IL = input_lens()
    pp, tpl = IL.pp, IL.template or {}
    voc = lambda c, k: [_clean(v) for v in pp.vocabs.get(c, [])[:k]]  # noqa: E731
    prods = tpl.get("products", {})
    return {"fields": INPUT_FIELDS, "ProductCD": voc("ProductCD", 8), "card4": voc("card4", 6), "card6": voc("card6", 4),
            "P_emaildomain": voc("P_emaildomain", 18), "R_emaildomain": voc("R_emaildomain", 18),
            "addr1": voc("addr1", 8), "device": list(DEVICE_PRESETS),
            "D1_typical": {k: v["transaction"].get("D1") for k, v in prods.items()},
            "product_rows": {k: v["rows"] for k, v in prods.items()}, "threshold": IL.th["t_f1"] if IL.th else None,
            "bands": {k: IL.th[k] for k in ("t_b1", "t_b2", "t_b5") if IL.th and k in IL.th}, **_input_meta()}


# ---------------------------------------------------------------- live retrain (SSE)

@app.get("/api/retrain")
async def retrain(seed: int = 0, rows: int = 100_000, epochs: int = 3, variant: str = "V2"):
    if not _live_training():
        raise HTTPException(503, "Live retraining needs the training arrays and a GPU, so it runs only on a local "
                                 "install (make serve). The curves below are the recorded training runs.")
    rows = int(np.clip(rows, 5_000, 300_000)); epochs = int(np.clip(epochs, 1, 8))
    q: queue.Queue = queue.Queue()
    sel_cfg = lens().cfg
    fs = {"V0": "base", "V1": "base", "V2": "v2", "V3": "v3"}.get(variant, sel_cfg.feature_set)
    cfg = replace(sel_cfg, run_id=f"live_{uuid.uuid4().hex[:6]}", variant=f"live-{variant}", feature_set=fs,
                  use_transformer=variant != "V0", seed=seed, train_rows=rows, epochs=epochs, patience=epochs,
                  pretrained="", label_fraction=1.0, shuffle_labels=False,
                  out_dir=str(ARTIFACTS / "scratch" / f"live_{seed}_{int(time.time())}"))

    def work():
        try:
            t0 = time.time()
            q.put({"event": "start", "rows": rows, "epochs": epochs, "seed": seed, "variant": variant})
            out = train_run(cfg, progress=lambda r: q.put({"event": "epoch", **r, "elapsed": time.time() - t0}))
            m = json.loads((Path(out) / "metrics_val.json").read_text())
            q.put({"event": "done", **m, "elapsed": time.time() - t0})
        except Exception as e:      # surface the failure to the page
            q.put({"event": "error", "message": str(e)})

    threading.Thread(target=work, daemon=True).start()

    async def stream():
        last = time.monotonic()
        while True:
            try:
                msg = q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.2)
                if time.monotonic() - last > 10:              # a comment line keeps proxies from closing the stream
                    last = time.monotonic()
                    yield ": keep-alive\n\n"
                continue
            yield f"data: {json.dumps(msg, default=float)}\n\n"
            if msg["event"] in ("done", "error"):
                break

    return StreamingResponse(stream(), media_type="text/event-stream")


# ---------------------------------------------------------------- runs.csv (raw, for transparency)

@app.get("/api/runs")
def runs(source: str = ""):
    p = _source_dir(source) / "runs.csv"
    return JSONResponse(json.loads(pd.read_csv(p).to_json(orient="records")) if p.exists() else [])


# ---------------------------------------------------------------- front-end

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.exists() and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")


def main():
    import uvicorn
    uvicorn.run("fraudlens.server.app:app", host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()
