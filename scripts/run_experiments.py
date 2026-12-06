"""Experiment matrix (PLAN §5), validation-only. Resumable: finished runs are skipped.

Stages: search -> top2 seeds -> variants (V0/V1/V2/V3) -> RTD pretrain -> V4 -> label efficiency
        -> sanity models (S1/S2/S3) -> selection (val PR-AUC, mean of 5 seeds).
Nothing in this script opens the sealed answer key.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fraudlens import ARTIFACTS, REPORTS
from fraudlens.train import TrainConfig, pretrain_rtd, train_run

MODELS = ARTIFACTS / "models"
SEEDS = [0, 1, 2, 3, 4]
STATE = REPORTS / "experiments.json"


def log(msg):
    print(msg, flush=True)
    with open(REPORTS / "experiments.log", "a") as f:
        f.write(msg + "\n")


def run(cfg: TrainConfig) -> float:
    p = MODELS / cfg.run_id / "metrics_val.json"
    if not p.exists():
        train_run(cfg)
    m = json.loads(p.read_text())
    log(f"{cfg.run_id:<28} val PR-AUC {m['val_pr_auc']:.4f}  ROC {m['val_roc_auc']:.4f}  epoch {m['best_epoch']}")
    return m["val_pr_auc"]


def search_space(rng: random.Random, k: int) -> list[dict]:
    out = []
    for _ in range(k):
        d = rng.choice([32, 64])
        out.append(dict(d=d, n_layers=rng.choice([2, 3, 4]), n_heads=rng.choice([4, 8]),
                        lr=rng.choice([3e-4, 1e-3]), wd=rng.choice([1e-5, 1e-4]),
                        pos_weight=rng.choice([1.0, 5.0, 10.0, 27.0]),
                        attn_drop=rng.choice([0.1, 0.2]), ff_drop=rng.choice([0.1, 0.2]),
                        mlp_drop=rng.choice([0.1, 0.3]), mlp_hidden=rng.choice([(512, 256), (1024, 512)])))
    return out


def main(n_search: int = 8):
    REPORTS.mkdir(exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    base = TrainConfig(epochs=16, patience=4)

    # 1. random search on V2, seed 0
    log("== search (V2, seed 0)")
    space = search_space(random.Random(2026), n_search)
    scores = []
    for i, hp in enumerate(space):
        cfg = replace(base, run_id=f"search{i}_V2_s0", variant="V2", feature_set="v2", seed=0, **hp)
        scores.append(run(cfg))
    order = np.argsort(scores)[::-1]
    top2 = [int(i) for i in order[:2]]

    # 2. top-2 configs x 5 seeds
    log("== top-2 x 5 seeds")
    means = {}
    for i in top2:
        vals = [scores[i]] + [run(replace(base, run_id=f"search{i}_V2_s{s}", variant="V2", feature_set="v2",
                                         seed=s, **space[i])) for s in SEEDS[1:]]
        means[i] = float(np.mean(vals))
    win = max(means, key=means.get)
    hp = space[win]
    state.update(search=[{**space[i], "val_pr_auc": scores[i]} for i in range(len(space))], winner=win,
                 winner_hp=hp, top2_means={str(k): v for k, v in means.items()})
    STATE.write_text(json.dumps(state, indent=2, default=list))
    log(f"winner: search{win} {hp}")

    # 3. variants with the winning hyper-parameters (V2 runs are the winner's seeds)
    variants = {
        "V0": dict(feature_set="base", use_transformer=False),
        "V0_v2": dict(feature_set="v2", use_transformer=False),
        "V0_v3": dict(feature_set="v3", use_transformer=False),
        "V1": dict(feature_set="base"),
        "V3": dict(feature_set="v3"),
    }
    runs = {"V2": [f"search{win}_V2_s{s}" for s in SEEDS]}
    log("== variants x 5 seeds")
    for v, kw in variants.items():
        runs[v] = []
        for s in SEEDS:
            cfg = replace(base, run_id=f"{v}_s{s}", variant=v, seed=s, **hp, **kw)
            run(cfg); runs[v].append(cfg.run_id)

    def val_of(r):
        return json.loads((MODELS / r / "metrics_val.json").read_text())["val_pr_auc"]

    summary = {v: {"mean": float(np.mean([val_of(r) for r in rs])), "std": float(np.std([val_of(r) for r in rs])),
                   "runs": rs} for v, rs in runs.items()}
    best_fs = "v3" if summary["V3"]["mean"] > summary["V2"]["mean"] else "v2"

    # 4-5. RTD pretraining on unlabelled rows, then fine-tune (V4)
    log(f"== RTD pretraining on feature set {best_fs}")
    enc = MODELS / f"rtd_{best_fs}" / "encoder.pt"
    if not enc.exists():
        pretrain_rtd(replace(base, feature_set=best_fs, seed=0, lr=1e-3, **{k: v for k, v in hp.items() if k != "lr"}),
                     epochs=8, progress=lambda r: log(f"  rtd {r}"))
    runs["V4"] = []
    for s in SEEDS:
        cfg = replace(base, run_id=f"V4_s{s}", variant="V4", feature_set=best_fs, seed=s, pretrained=str(enc), **hp)
        run(cfg); runs["V4"].append(cfg.run_id)
    v_best_fs = "V3" if best_fs == "v3" else "V2"
    summary = {v: {"mean": float(np.mean([val_of(r) for r in rs])), "std": float(np.std([val_of(r) for r in rs])),
                   "runs": rs} for v, rs in runs.items()}

    # 6. label efficiency: fractions x {scratch, pretrained} x 3 seeds
    log("== label efficiency")
    le = []
    for frac in [0.01, 0.05, 0.10, 0.25, 1.0]:
        for pre in (False, True):
            for s in SEEDS[:3]:
                if frac == 1.0:
                    rid = runs["V4" if pre else v_best_fs][s]
                else:
                    rid = f"LE{int(frac * 100):03d}_{'pre' if pre else 'scr'}_s{s}"
                    run(replace(base, run_id=rid, variant="V4" if pre else v_best_fs, feature_set=best_fs, seed=s,
                                label_fraction=frac, pretrained=str(enc) if pre else "", **hp))
                le.append({"fraction": frac, "pretrained": pre, "seed": s, "run_id": rid, "val_pr_auc": val_of(rid)})

    # 7. sanity models (trained here, evaluated on test only after pre-registration)
    log("== sanity models")
    sanity = {
        "S1": replace(base, run_id="S1_shuffled_s0", variant="S1", feature_set=best_fs, shuffle_labels=True, epochs=6, **hp),
        "S2": replace(base, run_id="S2_id_only_s0", variant="S2", feature_set="id_only", epochs=6, **hp),
        "S3": replace(base, run_id="S3_dt_only_s0", variant="S3", feature_set="dt_only", epochs=6, **hp),
    }
    for c in sanity.values():
        run(c)

    # 8. selection on validation only
    cands = {v: s for v, s in summary.items() if v in ("V1", "V2", "V3", "V4")}
    sel_variant = max(cands, key=lambda v: cands[v]["mean"])
    sel_run = max(summary[sel_variant]["runs"], key=val_of)
    ablation = {"V2": "V0_v2", "V3": "V0_v3", "V4": "V0_v3" if best_fs == "v3" else "V0_v2", "V1": "V0"}[sel_variant]
    state.update(summary=summary, best_feature_set=best_fs, label_efficiency=le,
                 sanity={k: c.run_id for k, c in sanity.items()},
                 selection={"variant": sel_variant, "run_id": sel_run, "rule": "highest mean val PR-AUC over 5 seeds; "
                            "run = seed with highest val PR-AUC", "ablation_partner": ablation,
                            "ablation_run": summary[ablation]["runs"][summary[sel_variant]["runs"].index(sel_run)]})
    STATE.write_text(json.dumps(state, indent=2, default=list))
    log(f"== selected {sel_variant} -> {sel_run} (val PR-AUC mean {cands[sel_variant]['mean']:.4f})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
