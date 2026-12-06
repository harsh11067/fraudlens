"""Training (model spec §3) + replaced-token-detection pretraining (spec §5).

Arrays for a feature set are built once (preprocessor fitted on train only) and cached.
All tensors live on the GPU, so an epoch over ~400k rows takes seconds.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from . import ARTIFACTS, DATA, REPORTS
from .data.build_splits import git_commit
from .data.preprocess import Preprocessor
from .models.tab_transformer import RTDHead, TabTransformer, count_params

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARR = DATA / "processed" / "arrays"


@dataclass
class TrainConfig:
    run_id: str = "dev"
    variant: str = "V2"                 # V0 V1 V2 V3 V4 S1 S2 S3
    feature_set: str = "v2"
    use_transformer: bool = True
    d: int = 32
    n_layers: int = 3
    n_heads: int = 4
    attn_drop: float = 0.1
    ff_drop: float = 0.1
    mlp_hidden: tuple = (512, 256)
    mlp_drop: float = 0.2
    emb_dropout: float = 0.1
    lr: float = 1e-3
    wd: float = 1e-5
    pos_weight: float = 5.0
    batch: int = 2048
    epochs: int = 20
    patience: int = 4
    seed: int = 0
    label_fraction: float = 1.0
    train_rows: int = 0                 # >0: chronological prefix (Live Retrain)
    shuffle_labels: bool = False        # sanity S1
    pretrained: str = ""                # path to RTD encoder checkpoint (V4)
    encoder_lr_mult: float = 0.3
    out_dir: str = ""
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- data

def prepare_arrays(feature_set: str, force: bool = False) -> Path:
    out = ARR / feature_set
    if (out / "train.npz").exists() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)
    proc = DATA / "processed"
    train = pd.read_parquet(proc / "train.parquet")
    pp = Preprocessor(feature_set=feature_set).fit(train.drop(columns="isFraud"))
    pp.save(out / "preprocessor.pkl")

    def dump(name, df, y=None, chunk=100_000):
        # transform() is row-wise, so chunking gives identical arrays with a bounded memory peak
        X = df.drop(columns="isFraud", errors="ignore")
        parts = [pp.transform(X.iloc[i:i + chunk]) for i in range(0, len(X), chunk)]
        np.savez(out / f"{name}.npz", x_cat=np.concatenate([t["x_cat"].astype(np.int32) for t in parts]),
                 x_num=np.concatenate([t["x_num"] for t in parts]),
                 n_unknown=np.concatenate([t["n_unknown"] for t in parts]), tid=df["TransactionID"].to_numpy(),
                 **({"y": y.astype(np.float32)} if y is not None else {}))

    dump("train", train, train["isFraud"].to_numpy()); del train
    val = pd.read_parquet(proc / "val.parquet"); dump("val", val, val["isFraud"].to_numpy()); del val
    dump("test", pd.read_parquet(ARTIFACTS / "sealed" / "test_X.parquet"))     # features only
    if (proc / "unlabelled.parquet").exists():
        dump("unlabelled", pd.read_parquet(proc / "unlabelled.parquet"))
    return out


def load_split(feature_set: str, split: str) -> dict:
    with np.load(ARR / feature_set / f"{split}.npz") as z:
        return {k: z[k] for k in z.files}


def set_seed(seed: int):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig, pp: Preprocessor) -> TabTransformer:
    return TabTransformer(pp.vocab_sizes, len(pp.num_names), d=cfg.d, n_layers=cfg.n_layers, n_heads=cfg.n_heads,
                          attn_drop=cfg.attn_drop, ff_drop=cfg.ff_drop, mlp_hidden=tuple(cfg.mlp_hidden),
                          mlp_drop=cfg.mlp_drop, use_transformer=cfg.use_transformer, emb_dropout=cfg.emb_dropout)


@torch.no_grad()
def predict_logits(model: nn.Module, x_cat: torch.Tensor, x_num: torch.Tensor, bs: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x_cat), bs):
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            out.append(model(x_cat[i:i + bs], x_num[i:i + bs]).float())
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def _to_dev(a: np.ndarray, dtype) -> torch.Tensor:
    return torch.as_tensor(a, dtype=dtype, device=DEV)


# ---------------------------------------------------------------- supervised training

def train_run(cfg: TrainConfig, progress=None) -> Path:
    set_seed(cfg.seed)
    fs_dir = prepare_arrays(cfg.feature_set)
    pp = Preprocessor.load(fs_dir / "preprocessor.pkl")
    tr, va = load_split(cfg.feature_set, "train"), load_split(cfg.feature_set, "val")
    idx = np.arange(len(tr["y"]))
    if cfg.train_rows:
        idx = idx[: cfg.train_rows]
    if cfg.label_fraction < 1.0:
        rng = np.random.default_rng(cfg.seed)
        keep = [rng.choice(idx[tr["y"][idx] == c], max(1, int(round(cfg.label_fraction * (tr["y"][idx] == c).sum()))),
                           replace=False) for c in (0, 1)]
        idx = np.sort(np.concatenate(keep))
    y_np = tr["y"][idx].copy()
    if cfg.shuffle_labels:
        np.random.default_rng(cfg.seed + 99).shuffle(y_np)
    xc, xn, y = _to_dev(tr["x_cat"][idx], torch.long), _to_dev(tr["x_num"][idx], torch.float32), _to_dev(y_np, torch.float32)
    vxc, vxn = _to_dev(va["x_cat"], torch.long), _to_dev(va["x_num"], torch.float32)
    vy = va["y"]

    model = build_model(cfg, pp).to(DEV)
    if cfg.pretrained:
        sd = torch.load(cfg.pretrained, map_location=DEV)
        missing = model.load_state_dict(sd, strict=False)
        assert not [k for k in missing.unexpected_keys], missing.unexpected_keys
        enc = [p for n, p in model.named_parameters() if not n.startswith(("head", "num_norm"))]
        rest = [p for n, p in model.named_parameters() if n.startswith(("head", "num_norm"))]
        groups = [{"params": enc, "lr": cfg.lr * cfg.encoder_lr_mult}, {"params": rest, "lr": cfg.lr}]
    else:
        groups = [{"params": model.parameters(), "lr": cfg.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.wd)
    n = len(y)
    steps_per_epoch = max(1, math.ceil(n / cfg.batch))
    total = steps_per_epoch * cfg.epochs
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.pos_weight, device=DEV))

    best, best_state, best_epoch, bad, log = -1.0, None, -1, 0, []
    t_start = time.time()
    for ep in range(cfg.epochs):
        model.train()
        t0, tot, cnt = time.time(), torch.zeros((), device=DEV), 0
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, cfg.batch):
            b = perm[i:i + cfg.batch]
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                loss = lossf(model(xc[b], xn[b]).float(), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.detach() * len(b); cnt += len(b)
        tot = float(tot)
        vl = predict_logits(model, vxc, vxn)
        vp = 1 / (1 + np.exp(-vl))
        val_loss = float(np.mean(-(vy * np.log(vp + 1e-7) + (1 - vy) * np.log(1 - vp + 1e-7))))
        ap = float(average_precision_score(vy, vl)); auc = float(roc_auc_score(vy, vl))
        row = {"epoch": ep + 1, "train_loss": tot / cnt, "val_loss": val_loss, "val_pr_auc": ap, "val_roc_auc": auc,
               "frac_pred_pos": float((vp > 0.5).mean()), "seconds": time.time() - t0}
        log.append(row)
        if progress:
            progress(row)
        if ap > best:
            best, best_epoch, bad = ap, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    vl = predict_logits(model, vxc, vxn)

    out = Path(cfg.out_dir) if cfg.out_dir else ARTIFACTS / "models" / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    np.save(out / "val_logits.npy", vl.astype(np.float32))
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    metrics = {"val_pr_auc": best, "val_roc_auc": float(roc_auc_score(vy, vl)), "best_epoch": best_epoch,
               "epochs_run": len(log), "train_rows": int(n), "train_fraud": int(y_np.sum())}
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))
    card = {"run_id": cfg.run_id, "variant": cfg.variant, "feature_set": cfg.feature_set,
            "params": count_params(model), "n_tokens": len(pp.token_names), "n_numeric": len(pp.num_names),
            "train_seconds": round(time.time() - t_start, 1),
            "hardware": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu",
            "git_commit": git_commit(), "data_manifest": json.loads((ARTIFACTS / "splits" / "manifest.json").read_text())["sha256"]}
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    if not cfg.out_dir:                      # scratch runs (live retraining in the app) never enter the experiment log
        _append_runs_csv(cfg, metrics, card)
    return out


def _append_runs_csv(cfg, metrics, card):
    REPORTS.mkdir(exist_ok=True)
    row = {"run_id": cfg.run_id, "variant": cfg.variant, "seed": cfg.seed, "d": cfg.d, "layers": cfg.n_layers,
           "heads": cfg.n_heads, "lr": cfg.lr, "wd": cfg.wd, "pos_weight": cfg.pos_weight,
           "mlp": "x".join(map(str, cfg.mlp_hidden)), "label_fraction": cfg.label_fraction,
           "pretrained": bool(cfg.pretrained), **metrics, "params": card["params"], "train_seconds": card["train_seconds"]}
    p = REPORTS / "runs.csv"
    pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)


# ---------------------------------------------------------------- RTD pretraining (Stretch A)

def pretrain_rtd(cfg: TrainConfig, epochs: int = 10, p_replace: float = 0.3, out_path: Path | None = None,
                 progress=None) -> Path:
    """Pretrain embeddings + transformer on UNLABELLED rows: train-split features + Kaggle test pool.
    Local val and sealed test rows are excluded so the evaluation stays clean."""
    set_seed(cfg.seed)
    fs_dir = prepare_arrays(cfg.feature_set)
    pp = Preprocessor.load(fs_dir / "preprocessor.pkl")
    tr = load_split(cfg.feature_set, "train")
    pools = [tr["x_cat"]]
    if (fs_dir / "unlabelled.npz").exists():
        pools.append(load_split(cfg.feature_set, "unlabelled")["x_cat"])
    X = _to_dev(np.concatenate(pools), torch.long)
    marg = _to_dev(tr["x_cat"], torch.long)                    # sample replacements from TRAIN marginals
    model = build_model(cfg, pp).to(DEV)
    head = RTDHead(model.m, cfg.d).to(DEV)
    params = [p for n, p in model.named_parameters() if not n.startswith(("head", "num_norm"))] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.wd)
    n, bs = len(X), 2048
    total = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    hist = []
    for ep in range(epochs):
        model.train(); head.train()
        perm = torch.randperm(n, device=DEV); tot = cnt = 0; acc = 0.0
        for i in range(0, n, bs):
            xb = X[perm[i:i + bs]]
            mask = torch.rand(xb.shape, device=DEV) < p_replace
            # each cell gets an independent donor row -> replacement drawn from that column's train marginal
            donor = torch.gather(marg, 0, torch.randint(0, len(marg), xb.shape, device=DEV))
            xr = torch.where(mask, donor, xb)
            target = (xr != xb).float()
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                h, _ = model.encode(xr)
                logits = head(h).float()
            loss = lossf(logits, target)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            tot += loss.item() * len(xb); cnt += len(xb)
            acc += ((logits > 0).float() == target).float().mean().item() * len(xb)
        row = {"epoch": ep + 1, "rtd_loss": tot / cnt, "rtd_acc": acc / cnt}
        hist.append(row)
        if progress:
            progress(row)
    enc_state = {k: v for k, v in model.state_dict().items() if not k.startswith(("head", "num_norm"))}
    out_path = out_path or ARTIFACTS / "models" / f"rtd_{cfg.feature_set}" / "encoder.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(enc_state, out_path)
    pd.DataFrame(hist).to_csv(out_path.parent / "pretrain_log.csv", index=False)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="V2")
    ap.add_argument("--feature-set", default="v2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-transformer", action="store_true")
    a = ap.parse_args()
    cfg = TrainConfig(run_id=f"{a.variant}_dev_s{a.seed}", variant=a.variant, feature_set=a.feature_set,
                      epochs=a.epochs, seed=a.seed, use_transformer=not a.no_transformer)
    out = train_run(cfg, progress=lambda r: print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})))
    print(out, (out / "metrics_val.json").read_text())


if __name__ == "__main__":
    main()
