"""Sealed evaluation (evaluation protocol §3-§9).

    python -m fraudlens.evaluation.evaluate preregister   # val-only: calibrate, thresholds, hashes, git commit
    python -m fraudlens.evaluation.evaluate test          # the ONE sealed-test run + comparisons/sanity/slices
    python -m fraudlens.evaluation.evaluate export        # figures/data for the web app

This module and challenge/reveal.py are the only code allowed to open the answer key
(enforced by tests/test_no_label_leak.py).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import ARTIFACTS, DATA, REPORTS, ROOT
from ..calibrate import conformal_set, ece, fit_all, reliability
from ..data.build_splits import git_commit, sha256
from ..predict import DEV, FraudLens
from .metrics import (BUDGETS, at_budget, at_threshold, bootstrap, curve_points, paired_bootstrap, pr_auc,
                      roc_auc)

MODELS = ARTIFACTS / "models"
SEALED = ARTIFACTS / "sealed"
ANSWER_KEY = SEALED / "answer_key.parquet"
N_BOOT = 1000


def _state() -> dict:
    return json.loads((REPORTS / "experiments.json").read_text())


def _manifest() -> dict:
    return json.loads((ARTIFACTS / "splits" / "manifest.json").read_text())


def _val_df():
    v = pd.read_parquet(DATA / "processed" / "val.parquet")
    return v.drop(columns="isFraud"), v["isFraud"].to_numpy()


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. pre-registration (val only)

def preregister():
    st = _state()
    sel = st["selection"]
    run_dir = MODELS / sel["run_id"]
    feature_set = json.loads((run_dir / "config.json").read_text())["feature_set"]
    shutil.copy(DATA / "processed" / "arrays" / feature_set / "preprocessor.pkl", run_dir / "preprocessor.pkl")
    lens = FraudLens(run_dir)
    vdf, vy = _val_df()
    vs = lens.score(vdf)
    np.save(run_dir / "val_logits.npy", vs["logit"].to_numpy().astype(np.float32))   # fp32 inference path
    th = fit_all(run_dir, vy)
    man = _manifest()
    test_hashes = {"test_X": sha256(SEALED / "test_X.parquet"), "answer_key": sha256(ANSWER_KEY)}
    assert test_hashes == man["sha256"], "sealed files changed since the split was built"
    (ARTIFACTS / "selected.json").write_text(json.dumps({**sel, "feature_set": feature_set}, indent=2))
    summ = st["summary"]
    text = f"""# Pre-registration — FraudLens final evaluation

Written by `evaluate.py preregister` and committed to git **before** the sealed test set is scored.
The commit timestamp proves that the model, threshold and test files were fixed before results existed.

| Item | Value |
|---|---|
| Date (UTC) | {datetime.now(timezone.utc).isoformat(timespec='seconds')} |
| Data source | `{man['source']}` {'(FraudLens-Synth: IEEE-CIS schema replica — results are SYNTH)' if man['source'] == 'synth' else '(IEEE-CIS)'} |
| Git commit of code | `{git_commit()}` |
| Selected variant | **{sel['variant']}** (highest mean val PR-AUC over 5 seeds: {summ[sel['variant']]['mean']:.4f} ± {summ[sel['variant']]['std']:.4f}) |
| Selected run_id | `{sel['run_id']}` (seed with the highest val PR-AUC) |
| Ablation partner (transformer removed) | `{sel['ablation_run']}` |
| SHA-256 model.pt | `{_file_hash(run_dir / 'model.pt')}` |
| SHA-256 preprocessor.pkl | `{_file_hash(run_dir / 'preprocessor.pkl')}` |
| SHA-256 sealed/test_X.parquet | `{test_hashes['test_X']}` (= manifest) |
| SHA-256 sealed/answer_key.parquet | `{test_hashes['answer_key']}` (= manifest) |
| Calibrator | {th['calibrator']['kind']} (2-fold cross-fitted val Brier: {json.dumps({k: round(v, 5) for k, v in th['calibrator_cv_brier'].items()})}) |
| Decision threshold | t_f1 = {th['t_f1']:.6f} (fit on val) |
| Alert budgets | t_b1 = {th['t_b1']:.6f}, t_b2 = {th['t_b2']:.6f}, t_b5 = {th['t_b5']:.6f} |
| Conformal (α = 0.10) | fraud ∈ set ⇔ logit ≥ {th['conformal']['0.10']['q_fraud_logit']:.4f}; legit ∈ set ⇔ logit ≤ {th['conformal']['0.10']['q_legit_logit']:.4f} |

**Primary metric:** PR-AUC on the full sealed test set, 95% bootstrap CI (1000 resamples), plus a day-block bootstrap.
**Comparison claim to test:** selected − transformer-removed partner, paired bootstrap 95% CI on PR-AUC.
**Slices:** seen/unseen uid; ProductCD; has_identity; amount quartiles; first/second half of the test period.
**Sanity checks:** S1 shuffled labels, S2 TransactionID-only, S3 TransactionDT-only, S4 preprocessor refit, S5 app = offline.
**Conformal claim:** label-conditional coverage on the sealed test ≥ 90% for each class (checked, not assumed).
"""
    (REPORTS / "preregistration.md").write_text(text)
    try:
        subprocess.run(["git", "add", "-f", "reports/preregistration.md", "artifacts/selected.json",
                        f"artifacts/models/{sel['run_id']}/threshold.json", "reports/experiments.json",
                        "reports/runs.csv", "artifacts/splits/manifest.json"], cwd=ROOT, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"Pre-registration: {sel['variant']} {sel['run_id']} "
                        "(model + sealed test hashes fixed before the test run)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                       cwd=ROOT, check=True)
        print("pre-registration committed:", git_commit())
    except Exception as e:      # still usable outside git, but say so loudly
        print("WARNING: could not commit pre-registration:", e)
    print(text)


# ---------------------------------------------------------------- 2. the sealed test run

def _test_logits(run_id: str, cache: dict) -> np.ndarray:
    p = MODELS / run_id / "test_logits.npy"
    if p.exists():
        return np.load(p).astype(float)
    lens = FraudLens(MODELS / run_id)
    fs = lens.cfg.feature_set
    if fs not in cache:
        df, _ = lens.prepare(pd.read_parquet(SEALED / "test_X.parquet"))
        cache[fs] = lens.tensors(df)
    t = cache[fs]
    lg = lens.logits(t["x_cat"], t["x_num"])
    np.save(p, lg.astype(np.float32))
    return lg


def _summary(y, s, groups=None, n_boot=N_BOOT):
    out = {"pr_auc": pr_auc(y, s), "roc_auc": roc_auc(y, s)}
    out["pr_auc_ci"] = bootstrap(pr_auc, y, s, n_boot)
    out["roc_auc_ci"] = bootstrap(roc_auc, y, s, n_boot, seed=1)
    if groups is not None:
        out["pr_auc_ci_day_block"] = bootstrap(pr_auc, y, s, n_boot // 2, seed=2, groups=groups)
    for k in BUDGETS:
        out[f"budget_{int(k * 100)}"] = at_budget(y, s, k)
    return out


def test():
    prereg = REPORTS / "preregistration.md"
    assert prereg.exists(), "run `preregister` first"
    sel = json.loads((ARTIFACTS / "selected.json").read_text())
    st = _state()
    man = _manifest()
    assert {"test_X": sha256(SEALED / "test_X.parquet"), "answer_key": sha256(ANSWER_KEY)} == man["sha256"]
    run_dir = MODELS / sel["run_id"]
    assert _file_hash(run_dir / "model.pt") in prereg.read_text(), "model changed after pre-registration"

    lens = FraudLens(run_dir)
    test_x = pd.read_parquet(SEALED / "test_X.parquet")
    scored = lens.score(test_x)
    scored[["TransactionID", "logit", "prob"]].to_parquet(run_dir / "test_scores.parquet", index=False)
    np.save(run_dir / "test_logits.npy", scored["logit"].to_numpy().astype(np.float32))

    key = pd.read_parquet(ANSWER_KEY)                                    # <- the one read of the labels
    y = key.set_index("TransactionID").loc[scored["TransactionID"], "isFraud"].to_numpy()
    prob, logit = scored["prob"].to_numpy(), scored["logit"].to_numpy()
    day = (test_x["TransactionDT"].to_numpy() // 86400)
    th = lens.th
    res = {"source": man["source"], "selected": sel, "data": {k: man[k] for k in ("train", "val", "test")},
           "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit()}

    main = _summary(y, prob, groups=day)
    main["at_t_f1"] = {"threshold": th["t_f1"], **at_threshold(y, prob, th["t_f1"])}
    main["always_legit_accuracy"] = float(1 - y.mean())
    main["brier"] = float(np.mean((prob - y) ** 2)); main["ece"] = ece(prob, y)
    main["reliability"] = reliability(prob, y)
    main["curves"] = curve_points(y, prob)
    main["prevalence"] = float(y.mean())
    cov = {}
    for a, conf in th["conformal"].items():
        cs = conformal_set(logit, conf)
        cov[a] = {"coverage_fraud": float(np.isin(cs[y == 1], [1, 2]).mean()),
                  "coverage_legit": float(np.isin(cs[y == 0], [0, 2]).mean()),
                  "share_uncertain": float((cs == 2).mean()), "share_singleton_fraud": float((cs == 1).mean()),
                  "share_empty": float((cs == 3).mean()), "target": 1 - float(a)}
    main["conformal"] = cov
    res["main"] = main
    print(f"[test] selected {sel['run_id']}: PR-AUC {main['pr_auc']:.4f} "
          f"[{main['pr_auc_ci']['lo']:.4f}, {main['pr_auc_ci']['hi']:.4f}]  ROC {main['roc_auc']:.4f}", flush=True)

    # ---- comparison table (selection already frozen; this cannot influence it)
    cache: dict = {}
    comp = {"B0 constant": {"pr_auc": float(y.mean()), "roc_auc": 0.5, "recall_2": 0.02}}
    rng = np.random.default_rng(0)
    rnd = rng.random(len(y))
    comp["B1 random"] = {"pr_auc": pr_auc(y, rnd), "roc_auc": roc_auc(y, rnd), "recall_2": at_budget(y, rnd, 0.02)["recall"]}
    seed_scores = {}
    for v, info in st["summary"].items():
        rows = []
        for rid in info["runs"]:
            lg = _test_logits(rid, cache)
            seed_scores[rid] = lg
            rows.append({"pr_auc": pr_auc(y, lg), "roc_auc": roc_auc(y, lg), "recall_2": at_budget(y, lg, 0.02)["recall"]})
        df = pd.DataFrame(rows)
        comp[v] = {**{f"{k}": float(df[k].mean()) for k in df}, **{f"{k}_std": float(df[k].std()) for k in df},
                   "val_pr_auc_mean": info["mean"], "n_seeds": len(rows)}
    # paired bootstrap: every variant vs its transformer-removed partner, matched seeds
    partner = {"V1": "V0", "V2": "V0_v2", "V3": "V0_v3", "V4": "V0_v3" if st["best_feature_set"] == "v3" else "V0_v2"}
    for v, p in partner.items():
        if v in st["summary"]:
            a_runs, b_runs = st["summary"][v]["runs"], st["summary"][p]["runs"]
            deltas = [paired_bootstrap(pr_auc, y, seed_scores[a], seed_scores[b], 300, seed=i)
                      for i, (a, b) in enumerate(zip(a_runs, b_runs))]
            comp[v]["delta_vs_partner"] = {"partner": p, "per_seed": deltas,
                                           "mean_delta": float(np.mean([d["delta"] for d in deltas]))}
    main_delta = paired_bootstrap(pr_auc, y, logit, _test_logits(sel["ablation_run"], cache), N_BOOT, seed=7)
    res["ablation"] = {"selected": sel["run_id"], "partner": sel["ablation_run"], **main_delta,
                       "roc": paired_bootstrap(roc_auc, y, logit, _test_logits(sel["ablation_run"], cache), 500, seed=8)}
    res["comparison"] = comp

    # ---- sanity checks
    san = {}
    for k, rid in st["sanity"].items():
        lg = _test_logits(rid, cache)
        san[k] = {"run_id": rid, "pr_auc": pr_auc(y, lg), "roc_auc": roc_auc(y, lg), "prevalence": float(y.mean())}
    san["S1"]["pass"] = san["S1"]["pr_auc"] < 2 * y.mean()
    san["S2"]["pass"] = san["S2"]["roc_auc"] < 0.65
    san["S3"]["pass"] = True                                  # documents drift; no pass/fail by design
    prep, _ = lens.prepare(test_x.iloc[:5000])
    t1, t2 = lens.pp.transform(prep), lens.pp.transform(prep)
    sizes_before = list(lens.pp.vocab_sizes)
    san["S4"] = {"identical_transform": bool(np.array_equal(t1["x_cat"], t2["x_cat"]) and np.allclose(t1["x_num"], t2["x_num"])),
                 "vocab_unchanged": sizes_before == list(lens.pp.vocab_sizes)}
    san["S4"]["pass"] = san["S4"]["identical_transform"] and san["S4"]["vocab_unchanged"]
    res["sanity"] = san

    # ---- slices
    train_meta = pd.read_parquet(DATA / "processed" / "train.parquet", columns=["uid", "TransactionAmt"])
    tprep, _ = lens.prepare(test_x)
    seen = tprep["uid"].isin(set(train_meta["uid"])).to_numpy()
    q = np.quantile(train_meta["TransactionAmt"], [0.25, 0.5, 0.75])
    amt_q = np.digitize(tprep["TransactionAmt"].to_numpy(), q)
    half = day >= np.median(day)
    slices = {"uid seen in train": seen, "uid unseen (new accounts)": ~seen}
    for pc in sorted(tprep["ProductCD"].dropna().unique()):
        slices[f"ProductCD = {pc}"] = (tprep["ProductCD"] == pc).to_numpy()
    slices["has_identity = 1"] = tprep["has_identity"].to_numpy() == 1
    slices["has_identity = 0"] = tprep["has_identity"].to_numpy() == 0
    for i, nm in enumerate(["amount Q1", "amount Q2", "amount Q3", "amount Q4"]):
        slices[nm] = amt_q == i
    slices["test period, first half"] = ~half
    slices["test period, second half"] = half
    t_b2 = th["t_b2"]
    res["slices"] = []
    for nm, msk in slices.items():
        ys, ps = y[msk], prob[msk]
        res["slices"].append({"slice": nm, "n": int(msk.sum()), "fraud": int(ys.sum()), "pr_auc": pr_auc(ys, ps),
                              "pr_auc_ci": bootstrap(pr_auc, ys, ps, 200) if 0 < ys.sum() < len(ys) else None,
                              "recall_at_global_t_b2": float((ps[ys == 1] >= t_b2).mean()) if ys.sum() else None,
                              "prevalence": float(ys.mean()) if len(ys) else None})

    # ---- robustness: mask / corrupt k% of categorical tokens (model spec §7)
    res["robustness"] = robustness(y, sel, cache)

    # ---- label efficiency (Stretch A) on test
    le = []
    for r in st.get("label_efficiency", []):
        lg = _test_logits(r["run_id"], cache)
        le.append({**r, "test_pr_auc": pr_auc(y, lg), "test_roc_auc": roc_auc(y, lg)})
    res["label_efficiency"] = le

    (REPORTS / "results.json").write_text(json.dumps(res, indent=2, default=float))
    write_markdown(res)
    print("[test] wrote reports/results.json and reports/results.md")


@torch.no_grad()
def robustness(y, sel, cache, ks=(0.0, 0.1, 0.2, 0.3, 0.5), n_masks=3):
    out = []
    for name, rid in (("selected", sel["run_id"]), ("transformer removed", sel["ablation_run"])):
        lens = FraudLens(MODELS / rid)
        t = cache[lens.cfg.feature_set]
        xc, xn = t["x_cat"], t["x_num"]
        g = torch.Generator(device=DEV)
        for mode in ("missing", "noisy"):
            for k in ks:
                vals = []
                for r in range(n_masks):
                    g.manual_seed(1000 * r + int(k * 100))
                    mask = torch.rand(xc.shape, generator=g, device=DEV) < k
                    if mode == "missing":
                        xm = torch.where(mask, torch.zeros_like(xc), xc)
                    else:   # random valid value of the same column, taken from another row
                        donor = torch.gather(xc, 0, torch.randint(0, len(xc), xc.shape, generator=g, device=DEV))
                        xm = torch.where(mask, donor, xc)
                    vals.append(pr_auc(y, lens.logits(xm, xn)))
                out.append({"model": name, "run_id": rid, "mode": mode, "k": k,
                            "pr_auc": float(np.mean(vals)), "pr_auc_std": float(np.std(vals))})
    return out


def write_markdown(res: dict):
    m, src = res["main"], res["source"]
    synth = src == "synth"
    L = [f"# FraudLens — results{' (SYNTH: FraudLens-Synth, IEEE-CIS schema replica)' if synth else ''}", "",
         f"Evaluated {res['evaluated_utc']} at commit `{res['git_commit'][:10]}`. Selected **{res['selected']['variant']}** "
         f"`{res['selected']['run_id']}`, pre-registered in `reports/preregistration.md`.", "", "## Data", "",
         "| Split | Rows | Fraud | Prevalence | Days |", "|---|---|---|---|---|"]
    for k, v in res["data"].items():
        L.append(f"| {k} | {v['rows']:,} | {v['fraud']:,} | {v['prevalence']:.4f} | {v['days']} |")
    ci = m["pr_auc_ci"]; rc = m["roc_auc_ci"]; t = m["at_t_f1"]
    L += ["", "## Main result (sealed test, single pre-registered run)", "", "| Metric | Value | 95% CI |", "|---|---|---|",
          f"| PR-AUC | {m['pr_auc']:.4f} | [{ci['lo']:.4f}, {ci['hi']:.4f}] (day-block: [{m['pr_auc_ci_day_block']['lo']:.4f}, {m['pr_auc_ci_day_block']['hi']:.4f}]) |",
          f"| ROC-AUC | {m['roc_auc']:.4f} | [{rc['lo']:.4f}, {rc['hi']:.4f}] |",
          f"| Precision @ t_f1 | {t['precision']:.4f} | |", f"| Recall @ t_f1 | {t['recall']:.4f} | |", f"| F1 @ t_f1 | {t['f1']:.4f} | |",
          f"| Recall @ 1% / 2% / 5% budget | {m['budget_1']['recall']:.3f} / {m['budget_2']['recall']:.3f} / {m['budget_5']['recall']:.3f} | |",
          f"| Precision @ 1% / 2% / 5% budget | {m['budget_1']['precision']:.3f} / {m['budget_2']['precision']:.3f} / {m['budget_5']['precision']:.3f} | |",
          f"| Brier / ECE | {m['brier']:.4f} / {m['ece']:.4f} | |",
          f"| Accuracy @ t_f1 (for reference) | {t['accuracy']:.4f} | always-legit = {m['always_legit_accuracy']:.4f} |", "",
          f"Confusion matrix @ t_f1 = {t['threshold']:.4f}: TP {t['tp']:,} · FP {t['fp']:,} · FN {t['fn']:,} · TN {t['tn']:,}", "",
          "## Transformer ablation (paired bootstrap on the sealed test)", "",
          f"Selected − transformer-removed partner (`{res['ablation']['partner']}`): Δ PR-AUC = **{res['ablation']['delta']:+.4f}** "
          f"[{res['ablation']['lo']:+.4f}, {res['ablation']['hi']:+.4f}]; Δ ROC-AUC = {res['ablation']['roc']['delta']:+.4f} "
          f"[{res['ablation']['roc']['lo']:+.4f}, {res['ablation']['roc']['hi']:+.4f}].", "",
          "## Comparison (test; 5-seed mean ± std)", "", "| Model | val PR-AUC | test PR-AUC | test ROC-AUC | Recall@2% | mean Δ PR-AUC vs partner |",
          "|---|---|---|---|---|---|"]
    for k, v in res["comparison"].items():
        d = v.get("delta_vs_partner")
        dtxt = "" if not d else "{:+.4f} vs {}".format(d["mean_delta"], d["partner"])
        L.append(f"| {k} | {v.get('val_pr_auc_mean', float('nan')):.4f} | {v['pr_auc']:.4f} ± {v.get('pr_auc_std', 0):.4f} | "
                 f"{v['roc_auc']:.4f} | {v['recall_2']:.3f} | {dtxt} |")
    L += ["", "## Sanity checks", "", "| Check | Result | Pass? |", "|---|---|---|"]
    s = res["sanity"]
    L += [f"| S1 shuffled labels | PR-AUC {s['S1']['pr_auc']:.4f} vs prevalence {s['S1']['prevalence']:.4f} | {'✅' if s['S1']['pass'] else '❌'} |",
          f"| S2 TransactionID only | ROC-AUC {s['S2']['roc_auc']:.4f} | {'✅' if s['S2']['pass'] else '❌ (see note)'} |",
          f"| S3 TransactionDT only | ROC-AUC {s['S3']['roc_auc']:.4f} (time-drift signal, documented) | n/a |",
          f"| S4 preprocessor refit | identical transform, vocab unchanged | {'✅' if s['S4']['pass'] else '❌'} |",
          "| S5 app = offline | `tests/test_app_matches_offline.py` | see pytest |", "",
          "## Conformal prediction sets (α fit on val, coverage measured on sealed test)", "",
          "| α | target | coverage (fraud) | coverage (legit) | share 'uncertain' |", "|---|---|---|---|---|"]
    for a, c in m["conformal"].items():
        L.append(f"| {a} | {c['target']:.2f} | {c['coverage_fraud']:.3f} | {c['coverage_legit']:.3f} | {c['share_uncertain']:.3f} |")
    L += ["", "## Slices", "", "| Slice | n | Fraud | PR-AUC [CI] | Recall @ global t_b2 |", "|---|---|---|---|---|"]
    for r in res["slices"]:
        ci = r["pr_auc_ci"]
        citxt = " [{:.3f}, {:.3f}]".format(ci["lo"], ci["hi"]) if ci else ""
        rtxt = "" if r["recall_at_global_t_b2"] is None else "{:.3f}".format(r["recall_at_global_t_b2"])
        L.append(f"| {r['slice']} | {r['n']:,} | {r['fraud']:,} | {r['pr_auc']:.4f}{citxt} | {rtxt} |")
    L += ["", "## Robustness (PR-AUC vs % of categorical tokens corrupted)", "", "| Model | Mode | " + " | ".join(f"{int(k*100)}%" for k in (0, .1, .2, .3, .5)) + " |",
          "|---|---|" + "---|" * 5]
    rb = pd.DataFrame(res["robustness"])
    for (mdl, mode), g in rb.groupby(["model", "mode"]):
        L.append(f"| {mdl} | {mode} | " + " | ".join(f"{v:.4f}" for v in g.sort_values("k")["pr_auc"]) + " |")
    if res["label_efficiency"]:
        le = pd.DataFrame(res["label_efficiency"]).groupby(["fraction", "pretrained"])["test_pr_auc"].agg(["mean", "std"]).reset_index()
        L += ["", "## Label efficiency (Stretch A: RTD pretraining)", "", "| Labelled fraction | scratch | pretrained |", "|---|---|---|"]
        for f, g in le.groupby("fraction"):
            sc = g[~g.pretrained].iloc[0]; pr = g[g.pretrained].iloc[0]
            L.append(f"| {f:.0%} | {sc['mean']:.4f} ± {sc['std']:.4f} | {pr['mean']:.4f} ± {pr['std']:.4f} |")
    L += ["", "## Failed experiments and limitations", "",
          "See `reports/runs.csv` for every run (including configs that lost the search). "
          + ("All numbers above come from **FraudLens-Synth**, a simulator with the IEEE-CIS schema; they show the "
             "pipeline works end to end and must be re-run on IEEE-CIS (`make ieee`) before any claim about real fraud." if synth else "")]
    (REPORTS / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    {"preregister": preregister, "test": test}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
