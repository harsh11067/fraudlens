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
from ..predict import EDITABLE, FraudLens, load_selected
from ..train import TrainConfig, train_run

app = FastAPI(title="FraudLens", version="0.4.0")
WEB = REPORTS / "web"
DIST = ROOT / "web" / "dist"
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
def test_pool() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "sealed" / "test_X.parquet").set_index("TransactionID", drop=False)


@lru_cache(maxsize=1)
def val_pool() -> pd.DataFrame:
    return pd.read_parquet(DATA / "processed" / "val.parquet").set_index("TransactionID", drop=False)


@lru_cache(maxsize=1)
def results() -> dict:
    p = REPORTS / "results.json"
    return json.loads(p.read_text()) if p.exists() else {}


SESSIONS: dict[str, Session] = {}
BATCHES: dict[str, dict] = {}


def session(sid: str) -> Session:
    if sid not in SESSIONS:
        SESSIONS[sid] = Session(sid)
    return SESSIONS[sid]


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
            "n_numeric": len(L.pp.num_names), "editable": EDITABLE,
            "preregistration": (REPORTS / "preregistration.md").read_text() if (REPORTS / "preregistration.md").exists() else None}


@app.get("/api/results")
def get_results():
    r = results()
    if not r:
        raise HTTPException(404, "no results yet: run `make evaluate`")
    exp = json.loads((REPORTS / "experiments.json").read_text())
    return {**r, "experiments": {k: exp[k] for k in ("search", "winner_hp", "summary") if k in exp}}


@app.get("/api/web/{name}")
def web_file(name: str):
    p = WEB / name
    if not p.exists() or p.parent != WEB:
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
    SESSIONS[s.id] = s
    return {"session_id": s.id}


class Draw(BaseModel):
    session_id: str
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
    session_id: str
    TransactionID: int
    seed: int
    human_guess: str | None = None        # "fraud" | "legit" | None
    human_confidence: float | None = None


@app.post("/api/challenge/commit")
def commit(c: Commit):
    s = session(c.session_id)
    L = lens()
    sc = L.score(get_row("test", c.TransactionID)).iloc[0]
    rec = {"TransactionID": c.TransactionID, "seed": c.seed, "prob": round(float(sc.prob), 8), "decision": sc.decision,
           "band": sc.band, "conformal_set": sc.conformal_set, "human_guess": c.human_guess,
           "human_confidence": c.human_confidence, "run_id": L.run_id}
    out = s.commit(rec)
    return out


class Reveal(BaseModel):
    session_id: str
    commit_hash: str


@app.post("/api/challenge/reveal")
def do_reveal(r: Reveal):
    s = session(r.session_id)
    try:
        res = rv.reveal(s, r.commit_hash)
    except PermissionError as e:
        raise HTTPException(403, str(e))
    return {**res, "scoreboard": scoreboard(s)}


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
    session_id: str
    seed: int
    n: int = 2000
    sampling: str = "random"


@app.post("/api/challenge/batch")
def batch_commit(b: Batch):
    if not 50 <= b.n <= 20000:
        raise HTTPException(400, "n must be between 50 and 20,000")
    s = session(b.session_id)
    ids = rv.sample_ids(b.seed, b.n, b.sampling)
    pool = test_pool()
    sc = lens().score(pool.loc[ids].reset_index(drop=True))
    probs = sc["prob"].to_numpy()
    leaves = [leaf(t, p) for t, p in zip(ids, probs)]
    levels = merkle_levels(leaves)
    root = levels[-1][0]
    s.append({"type": "batch_commit", "root": root, "n": len(ids), "seed": b.seed, "sampling": b.sampling,
              "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    BATCHES[root] = {"ids": ids, "probs": probs, "levels": levels, "session": s.id, "sampling": b.sampling}
    hist, _ = np.histogram(probs, bins=20, range=(0, 1))
    return {"root": root, "n": len(ids), "flagged": int((sc["decision"] == "flag").sum()), "prob_histogram": hist.tolist(),
            "depth": len(levels) - 1, "sampling": b.sampling}


class BatchReveal(BaseModel):
    session_id: str
    root: str


@app.post("/api/challenge/batch/reveal")
def batch_reveal(b: BatchReveal):
    if b.root not in BATCHES:
        raise HTTPException(404, "unknown batch")
    B = BATCHES[b.root]
    s = session(b.session_id)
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
    return {"live": live, "offline": comparison, "note": note}


@app.get("/api/challenge/proof/{root}/{tid}")
def proof(root: str, tid: int):
    B = BATCHES.get(root)
    if not B or tid not in B["ids"]:
        raise HTTPException(404, "not in batch")
    i = B["ids"].index(tid)
    lf = leaf(tid, float(B["probs"][i]))
    pr = merkle_proof(B["levels"], i)
    return {"TransactionID": tid, "prob": float(B["probs"][i]), "leaf": lf, "proof": pr, "root": root,
            "verified": verify_proof(lf, pr, root)}


@app.get("/api/challenge/log/{sid}")
def download_log(sid: str):
    s = session(sid)
    body = "\n".join(canonical(e) for e in s.entries())
    footer = canonical({"type": "salt_disclosure", "session": sid, "salt": s.salt, "verification": s.verify_all(),
                        "how_to_verify": "sha256(canonical_json(record) + salt) == commit_hash for every commit"})
    return Response(body + "\n" + footer + "\n", media_type="application/x-ndjson",
                    headers={"Content-Disposition": f'attachment; filename="fraudlens_challenge_{sid}.jsonl"'})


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
    TransactionID: int
    edits: dict = {}
    session_id: str | None = None


def _label_if_allowed(ref: RowRef):
    if ref.split == "val":
        return int(val_pool().loc[ref.TransactionID, "isFraud"])
    if ref.session_id and ref.TransactionID in rv.revealed_ids(session(ref.session_id)):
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
        except Exception as e:                                   # never block startup on a warm-up failure
            print("warm-up skipped:", e)
    threading.Thread(target=go, daemon=True).start()


@app.post("/api/explain")
def explain(ref: RowRef):
    row = get_row(ref.split, ref.TransactionID)
    if ref.edits:
        row = lens().apply_edits(row, ref.edits)
    ex = lens().explain(row)
    return {**ex, "features": readable(row), "label": None if ref.edits else _label_if_allowed(ref),
            "tokens_names": lens().pp.token_names, "hypothetical": bool(ref.edits)}


@app.post("/api/whatif")
def whatif(ref: RowRef):
    return lens().whatif(get_row(ref.split, ref.TransactionID), ref.edits)


@app.post("/api/surface")
def surface(ref: RowRef):
    row = get_row(ref.split, ref.TransactionID)
    amounts = np.round(np.logspace(0, np.log10(5000), 40), 2)
    hours = np.arange(24)
    grid = lens().surface(row, amounts, hours, ref.edits)
    return {"amounts": amounts.tolist(), "hours": hours.tolist(), "prob": np.round(grid, 5).tolist(),
            "threshold": lens().th["t_f1"], "origin": readable(row), "hypothetical": True}


@app.post("/api/counterfactual")
def counterfactual(ref: RowRef):
    return lens().counterfactual(get_row(ref.split, ref.TransactionID))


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


# ---------------------------------------------------------------- live retrain (SSE)

@app.get("/api/retrain")
async def retrain(seed: int = 0, rows: int = 100_000, epochs: int = 3, variant: str = "V2"):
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
def runs():
    p = REPORTS / "runs.csv"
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
