"""Pre-compute data for the web app (reads only val data + test FEATURES; never the answer key).

Outputs in reports/web/:
  val_points.bin      float32 x4 per val row: day, log10(amount), calibrated prob, label  (val is not sealed)
  test_points.bin     uint32 n, then float32 day[n], float32 log10amt[n], uint32 TransactionID[n]  (no labels)
  galaxy.json         contextual embeddings of the P_emaildomain token (selected vs transformer-removed), PCA-3D
  attention_mean.json mean attention (per layer, heads averaged) over val frauds vs val legit
  importance.json     global occlusion importance: Δ val PR-AUC when each token is set to <MISSING>
  training.json       per-epoch training curves of the selected run and its partner
  featured.json       a few val transactions worth investigating (high / borderline / low score)

Also artifacts/splits/input_template.json: per-product typical values for the Input lab (aggregates of
the training split, see predict.build_input_template).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .. import ARTIFACTS, DATA, REPORTS
from ..data.preprocess import MISSING
from ..predict import FraudLens, build_input_template
from .metrics import pr_auc

OUT = REPORTS / "web"
MODELS = ARTIFACTS / "models"


def write_input_template():
    man = json.loads((ARTIFACTS / "splits" / "manifest.json").read_text())
    train = pd.read_parquet(DATA / "processed" / "train.parquet")
    tpl = build_input_template(train, man["source"])
    (ARTIFACTS / "splits" / "input_template.json").write_text(json.dumps(tpl, indent=1, default=float))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_input_template()
    import os
    if os.environ.get("FRAUDLENS_RUN"):                      # local preview only; never used for the report
        sel = {"run_id": os.environ["FRAUDLENS_RUN"], "ablation_run": os.environ.get("FRAUDLENS_PARTNER", os.environ["FRAUDLENS_RUN"])}
    else:
        sel = json.loads((ARTIFACTS / "selected.json").read_text())
    lens = FraudLens(MODELS / sel["run_id"])
    partner = FraudLens(MODELS / sel["ablation_run"])

    val = pd.read_parquet(DATA / "processed" / "val.parquet")
    y = val["isFraud"].to_numpy()
    vdf, _ = lens.prepare(val.drop(columns="isFraud"))
    t = lens.tensors(vdf)
    lg = lens.logits(t["x_cat"], t["x_num"])
    p = lens.calibrated(lg)
    day = (val["TransactionDT"].to_numpy() / 86400.0)
    np.stack([day, np.log10(val["TransactionAmt"].to_numpy()), p, y], 1).astype(np.float32).tofile(OUT / "val_points.bin")

    test = pd.read_parquet(ARTIFACTS / "sealed" / "test_X.parquet", columns=["TransactionID", "TransactionDT", "TransactionAmt"])
    n = len(test)
    with open(OUT / "test_points.bin", "wb") as f:
        f.write(np.array([n], np.uint32).tobytes())
        f.write((test["TransactionDT"].to_numpy() / 86400.0).astype(np.float32).tobytes())
        f.write(np.log10(test["TransactionAmt"].to_numpy()).astype(np.float32).tobytes())
        f.write(test["TransactionID"].to_numpy().astype(np.uint32).tobytes())

    # ---- galaxy: same email domain, different contextual vectors depending on the rest of the row
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.choice(np.flatnonzero(y == 1), min(1500, int(y.sum())), replace=False),
                           rng.choice(np.flatnonzero(y == 0), 3500, replace=False)])
    j = lens.pp.token_names.index("P_emaildomain")
    galaxy = {"token": "P_emaildomain", "models": {}}
    for name, L in (("selected", lens), ("transformer removed", partner)):
        tt = L.tensors(vdf.iloc[pick])
        with torch.no_grad():
            L.model.eval()
            h, _ = L.model.encode(tt["x_cat"])
        E = h[:, L.pp.token_names.index("P_emaildomain")].float().cpu().numpy()
        E = E - E.mean(0)
        U, S, Vt = np.linalg.svd(E, full_matrices=False)
        P3 = E @ Vt[:3].T
        P3 /= np.abs(P3).max() + 1e-9
        galaxy["models"][name] = {"xyz": np.round(P3, 4).tolist(),
                                  "explained": np.round(S[:3] ** 2 / (S ** 2).sum(), 4).tolist(),
                                  "distinct_vectors": int(len(np.unique(np.round(E, 4), axis=0)))}
    dom = vdf["P_emaildomain"].iloc[pick].astype("string").fillna("<missing>").to_numpy()
    galaxy["domain"] = dom.tolist(); galaxy["label"] = y[pick].astype(int).tolist()
    galaxy["product"] = vdf["ProductCD"].iloc[pick].astype(str).tolist()
    (OUT / "galaxy.json").write_text(json.dumps(galaxy))

    # ---- mean attention: frauds vs legit (heads averaged, per layer)
    att = {"tokens": lens.pp.token_names}
    if lens.cfg.use_transformer:
        for name, cls in (("fraud", 1), ("legit", 0)):
            idx = rng.choice(np.flatnonzero(y == cls), 1500, replace=False)
            acc = None
            for i in range(0, len(idx), 500):
                b = idx[i:i + 500]
                with torch.no_grad():
                    _, A, _ = lens.model(t["x_cat"][b], t["x_num"][b], return_attn=True)
                s = A.float().mean(2).sum(0).cpu().numpy()          # (L, m, m)
                acc = s if acc is None else acc + s
            att[name] = np.round(acc / len(idx), 5).tolist()
    (OUT / "attention_mean.json").write_text(json.dumps(att))

    # ---- global occlusion importance on val
    base = pr_auc(y, lg)
    imp = []
    for k, name in enumerate(lens.pp.token_names):
        xc = t["x_cat"].clone(); xc[:, k] = MISSING
        imp.append({"token": name, "delta_pr_auc": float(base - pr_auc(y, lens.logits(xc, t["x_num"])))})
    imp.sort(key=lambda r: -r["delta_pr_auc"])
    (OUT / "importance.json").write_text(json.dumps({"base_val_pr_auc": base, "tokens": imp}))

    # ---- training curves
    curves = {}
    for name, rid in (("selected", sel["run_id"]), ("transformer removed", sel["ablation_run"])):
        curves[name] = pd.read_csv(MODELS / rid / "train_log.csv").to_dict(orient="records")
    exp = REPORTS / "experiments.json"
    pre = MODELS / f"rtd_{json.loads(exp.read_text())['best_feature_set']}" / "pretrain_log.csv" if exp.exists() else None
    if pre is not None and pre.exists():
        curves["rtd_pretraining"] = pd.read_csv(pre).to_dict(orient="records")
    (OUT / "training.json").write_text(json.dumps(curves))

    # ---- featured val transactions for the Investigate panel
    order = np.argsort(-p)
    th = lens.th
    border = np.flatnonzero(np.abs(p - th["t_f1"]) < 0.05)
    feat = {"high_fraud": [int(val.TransactionID.iloc[i]) for i in order[:400] if y[i] == 1][:4],
            "false_alarm": [int(val.TransactionID.iloc[i]) for i in order[:2000] if y[i] == 0][:3],
            "borderline": [int(val.TransactionID.iloc[i]) for i in border[:3]],
            "missed_fraud": [int(val.TransactionID.iloc[i]) for i in order[::-1] if y[i] == 1][:3],
            "clear_legit": [int(val.TransactionID.iloc[i]) for i in order[-2000:] if y[i] == 0][:3]}
    (OUT / "featured.json").write_text(json.dumps(feat))
    print("exported web data to", OUT)


if __name__ == "__main__":
    main()
