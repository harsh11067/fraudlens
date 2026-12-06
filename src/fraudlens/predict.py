"""The ONE inference path (app spec §0). Used by evaluation/evaluate.py and by the server.

It never imports or opens the sealed answer key. Inference runs in fp32 (no autocast) so that
scores are bit-stable across batch sizes — `tests/test_app_matches_offline.py` relies on it.
"""

from __future__ import annotations

import json
import pickle
import re
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import ARTIFACTS, DATA
from .calibrate import band_of, conformal_set
from .data.features import VELOCITY_COLS, add_derived, add_velocity
from .data.preprocess import MISSING, Preprocessor
from .models.tab_transformer import TabTransformer
from .train import TrainConfig, build_model

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SET_NAMES = {0: "legit", 1: "fraud", 2: "uncertain", 3: "outlier"}

EDITABLE = {   # readable fields a person may change in What-if (app spec §4)
    "TransactionAmt": "number", "ProductCD": "cat", "card4": "cat", "card6": "cat",
    "P_emaildomain": "cat", "R_emaildomain": "cat", "DeviceType": "cat", "DeviceInfo": "cat", "hour": "number",
}
# A transaction a person types in (Input lab). Everything else comes from a per-product template.
INPUT_FIELDS = {
    "TransactionAmt": "number", "ProductCD": "cat", "card4": "cat", "card6": "cat", "P_emaildomain": "cat",
    "R_emaildomain": "cat", "device": "preset", "addr1": "cat", "dist1": "number", "D1": "number",
    "hour": "number", "weekday": "number", "cnt_1h": "number", "cnt_24h": "number", "cnt_7d": "number",
}
DEVICE_PRESETS = {   # raw IEEE-CIS strings, so the derived device / OS / browser families come out as in the data
    "Windows PC, Chrome": {"DeviceType": "desktop", "DeviceInfo": "Windows", "id_30": "Windows 10", "id_31": "chrome 63.0"},
    "Windows PC, Internet Explorer": {"DeviceType": "desktop", "DeviceInfo": "Trident/7.0", "id_30": "Windows 7",
                                      "id_31": "ie 11.0 for desktop"},
    "Mac, Safari": {"DeviceType": "desktop", "DeviceInfo": "MacOS", "id_30": "Mac OS X 10_13_2", "id_31": "safari generic"},
    "iPhone, Safari": {"DeviceType": "mobile", "DeviceInfo": "iOS Device", "id_30": "iOS 11.2.1", "id_31": "mobile safari 11.0"},
    "Samsung phone, Chrome": {"DeviceType": "mobile", "DeviceInfo": "SM-G930V Build/NRD90M", "id_30": "Android 7.0",
                              "id_31": "chrome 63.0 for android"},
    "Linux PC, Firefox": {"DeviceType": "desktop", "DeviceInfo": "Linux", "id_30": "Linux", "id_31": "firefox 57.0"},
}
_TYPED = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "ProductCD", "card1", "card4", "card6", "addr1",
          "addr2", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo", "id_30", "id_31", "dist1", "D1"}
_RAW = re.compile(r"^(card[235]|C\d+|D\d+|M\d|V\d+|dist2|id_\d\d)$")

NUM_FAMILIES = {
    "amount": lambda c: c == "TransactionAmt",
    "C counters": lambda c: c.startswith("C") and c[1:].isdigit(),
    "D timedeltas": lambda c: c.startswith("D") and (c[1:].isdigit() or c.endswith("n")),
    "V engineered": lambda c: c.startswith("V") and c[1:].isdigit(),
    "velocity (past-only)": lambda c: c in VELOCITY_COLS,
    "distance": lambda c: c.startswith("dist"),
    "identity numeric": lambda c: c.startswith("id_"),
}


class FraudLens:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.cfg = TrainConfig(**{k: v for k, v in json.loads((self.run_dir / "config.json").read_text()).items()
                                  if k in TrainConfig.__dataclass_fields__})
        pp_path = self.run_dir / "preprocessor.pkl"
        if not pp_path.exists():
            pp_path = DATA / "processed" / "arrays" / self.cfg.feature_set / "preprocessor.pkl"
        self.pp: Preprocessor = Preprocessor.load(pp_path)
        self.model: TabTransformer = build_model(self.cfg, self.pp).to(DEV)
        self.model.load_state_dict(torch.load(self.run_dir / "model.pt", map_location=DEV))
        self.model.eval()
        cal_path = self.run_dir / "calibrator.pkl"
        self.calibrator = pickle.loads(cal_path.read_bytes()) if cal_path.exists() else None
        th_path = self.run_dir / "threshold.json"
        self.th = json.loads(th_path.read_text()) if th_path.exists() else None
        self.run_id = self.cfg.run_id
        tpl = next((p for p in (self.run_dir / "input_template.json", ARTIFACTS / "splits" / "input_template.json") if p.exists()), None)
        self.template = json.loads(tpl.read_text()) if tpl else None

    # ---------------------------------------------------------------- core
    def prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        warnings = []
        if "isFraud" in df.columns:
            raise ValueError("isFraud must be withheld before scoring")
        df = df.rename(columns={c: c.replace("id-", "id_") for c in df.columns if c.startswith("id-")})
        df = add_derived(df)
        if self.cfg.feature_set == "v3" and not set(VELOCITY_COLS) <= set(df.columns):
            df = add_velocity(df.sort_values("TransactionDT", kind="mergesort"))
            warnings.append("velocity features computed from the uploaded rows only (no earlier history)")
        return df, warnings

    def tensors(self, df: pd.DataFrame) -> dict:
        t = self.pp.transform(df)
        return {"x_cat": torch.as_tensor(t["x_cat"], dtype=torch.long, device=DEV),
                "x_num": torch.as_tensor(t["x_num"], dtype=torch.float32, device=DEV), "n_unknown": t["n_unknown"]}

    @torch.no_grad()
    def logits(self, x_cat: torch.Tensor, x_num: torch.Tensor, bs: int = 4096) -> np.ndarray:
        out = [self.model(x_cat[i:i + bs], x_num[i:i + bs]).float().cpu() for i in range(0, len(x_cat), bs)]
        return torch.cat(out).numpy().astype(np.float64) if out else np.zeros(0)

    def calibrated(self, logits: np.ndarray) -> np.ndarray:
        return self.calibrator(logits) if self.calibrator is not None else 1 / (1 + np.exp(-logits))

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """DataFrame[TransactionID, logit, raw_prob, prob, decision, band, conformal_set, n_unknown_tokens, warnings]."""
        df, warns = self.prepare(df)
        t = self.tensors(df)
        lg = self.logits(t["x_cat"], t["x_num"])
        prob = self.calibrated(lg)
        out = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy(), "logit": lg,
                            "raw_prob": 1 / (1 + np.exp(-lg)), "prob": prob})
        if self.th:
            out["decision"] = np.where(prob >= self.th["t_f1"], "flag", "pass")
            out["band"] = band_of(prob, self.th)
            conf = self.th["conformal"][self.th["conformal_default_alpha"]]
            out["conformal_set"] = pd.Series(conformal_set(lg, conf)).map(SET_NAMES).to_numpy()
        out["n_unknown_tokens"] = t["n_unknown"]
        row_warn = np.where(df["has_identity"].to_numpy() == 0, "no identity columns", "")
        out["warnings"] = ["; ".join([w for w in [rw, *warns] if w]) for rw in row_warn]
        return out

    # ---------------------------------------------------------------- explanation
    @torch.no_grad()
    def explain(self, row: pd.DataFrame, top_k: int = 12) -> dict:
        """Attention maps (all layers/heads), attention rollout, and occlusion importance for ONE row."""
        df, _ = self.prepare(row)
        t = self.tensors(df)
        xc, xn = t["x_cat"], t["x_num"]
        if self.cfg.use_transformer:
            logit, attn, _ = self.model(xc, xn, return_attn=True)
            A = attn[0].float().cpu().numpy()                                  # (L, h, m, m)
        else:
            logit, A = self.model(xc, xn), None
        base_logit = float(logit.float().cpu()[0])
        base_p = float(self.calibrated(np.array([base_logit]))[0])
        # occlusion: each token -> <MISSING>; each numeric family -> train median (standardised value)
        m = xc.shape[1]
        occ_cat = xc.repeat(m, 1); occ_cat[torch.arange(m), torch.arange(m)] = MISSING
        p_cat = self.calibrated(self.logits(occ_cat, xn.repeat(m, 1)))
        names = self.pp.num_names
        fams = {f: [i for i, c in enumerate(names) if fn(c.replace("isnan(", "").rstrip(")"))] for f, fn in NUM_FAMILIES.items()}
        fams = {f: ix for f, ix in fams.items() if ix}
        occ_num = xn.repeat(len(fams), 1)
        med = torch.as_tensor(np.array([(self.pp.medians.get(c, 0) - self.pp.means.get(c, 0)) / self.pp.stds.get(c, 1)
                                        if not c.startswith("isnan(") else 0.0 for c in names]), dtype=torch.float32, device=DEV)
        for r, ix in enumerate(fams.values()):
            occ_num[r, ix] = med[ix]
        p_num = self.calibrated(self.logits(xc.repeat(len(fams), 1), occ_num)) if fams else np.zeros(0)
        tokens = [{"name": n, "value": _jsonable(self.pp.decode(c, int(i)) if c in self.pp.vocabs or c in self.pp.bin_edges else i),
                   "delta": float(base_p - p_cat[j])}
                  for j, (n, c, i) in enumerate(zip(self.pp.token_names, self.pp.cat_cols + self.pp.bucket_cols, xc[0].tolist()))]
        occ = [{"feature": f"{t_['name']} = {t_['value']}", "kind": "token", "delta": t_["delta"]} for t_ in tokens]
        occ += [{"feature": f, "kind": "numeric family", "delta": float(base_p - p_num[r])} for r, f in enumerate(fams)]
        occ.sort(key=lambda r: -abs(r["delta"]))
        out = {"logit": base_logit, "prob": base_p, "tokens": tokens, "occlusion": occ[:top_k]}
        if A is not None:
            out["attention"] = np.round(A, 4).tolist()
            out["rollout"] = np.round(attention_rollout(A), 4).tolist()
        if self.th:
            out["band"] = str(band_of(np.array([base_p]), self.th)[0])
            out["decision"] = "flag" if base_p >= self.th["t_f1"] else "pass"
            conf = self.th["conformal"][self.th["conformal_default_alpha"]]
            out["conformal_set"] = SET_NAMES[int(conformal_set(np.array([base_logit]), conf)[0])]
        return out

    # ---------------------------------------------------------------- what-if (hypothetical)
    def apply_edits(self, row: pd.DataFrame, edits: dict) -> pd.DataFrame:
        r = row.copy()
        for k, v in edits.items():
            if k not in EDITABLE:
                raise ValueError(f"{k} is not an editable field")
            if k == "hour":
                dt = r["TransactionDT"].to_numpy()
                r["TransactionDT"] = dt - ((dt // 3600) % 24) * 3600 + int(v) * 3600
            else:
                r[k] = v
        return r

    def whatif(self, row: pd.DataFrame, edits: dict) -> dict:
        base = self.score(row).iloc[0]
        new = self.score(self.apply_edits(row, edits)).iloc[0]
        return {"original_prob": float(base.prob), "prob": float(new.prob), "delta": float(new.prob - base.prob),
                "band": new.get("band"), "decision": new.get("decision"), "hypothetical": True}

    def surface(self, row: pd.DataFrame, amounts: np.ndarray, hours: np.ndarray, edits: dict | None = None) -> np.ndarray:
        """Model probability over an amount × hour grid, everything else held at the row's real values."""
        r = self.apply_edits(row, edits or {})
        grid = pd.concat([r] * (len(amounts) * len(hours)), ignore_index=True)
        A, H = np.meshgrid(amounts, hours, indexing="ij")
        grid["TransactionAmt"] = A.ravel()
        dt = grid["TransactionDT"].to_numpy()
        grid["TransactionDT"] = dt - ((dt // 3600) % 24) * 3600 + H.ravel().astype(np.int64) * 3600
        return self.score(grid)["prob"].to_numpy().reshape(len(amounts), len(hours))

    def counterfactual(self, row: pd.DataFrame, max_edits: int = 3, candidates: dict | None = None) -> dict:
        """Greedy search for the smallest set of readable edits that flips the decision (hypothetical)."""
        base = self.score(row).iloc[0]
        flagged = base.prob >= self.th["t_f1"]
        cands = candidates or self.default_candidates(row)
        path, cur, cur_p = [], {}, float(base.prob)
        for _ in range(max_edits):
            trials = [(k, v) for k, vs in cands.items() if k not in cur for v in vs]
            if not trials:
                break
            rows = pd.concat([self.apply_edits(row, {**cur, k: v}) for k, v in trials], ignore_index=True)
            ps = self.score(rows)["prob"].to_numpy()
            j = int(np.argmin(ps) if flagged else np.argmax(ps))
            k, v = trials[j]
            cur[k] = v; cur_p = float(ps[j])
            path.append({"field": k, "value": _jsonable(v), "prob": cur_p})
            if (cur_p >= self.th["t_f1"]) != flagged:
                break
        return {"original_prob": float(base.prob), "flagged": bool(flagged), "path": path,
                "flipped": bool((cur_p >= self.th["t_f1"]) != flagged), "threshold": self.th["t_f1"], "hypothetical": True}

    def default_candidates(self, row: pd.DataFrame) -> dict:
        amt = float(row["TransactionAmt"].iloc[0])
        top = lambda c, k=5: [v for v in self.pp.vocabs.get(c, [])[:k]]  # noqa: E731
        return {"TransactionAmt": [round(amt * f, 2) for f in (0.1, 0.5, 2.0, 5.0)],
                "hour": [3, 9, 14, 20], "ProductCD": top("ProductCD"), "card6": top("card6", 2),
                "P_emaildomain": top("P_emaildomain", 6), "R_emaildomain": [None, *top("R_emaildomain", 4)],
                "DeviceType": ["desktop", "mobile"]}

    # ---------------------------------------------------------------- a typed-in transaction
    def row_from_fields(self, fields: dict) -> pd.DataFrame:
        """One raw IEEE-CIS-shaped row from the fields a person typed (INPUT_FIELDS).

        Columns nobody types (C counters, D timedeltas, M flags, V features, identity) take the typical
        value for the chosen product from the input template; identity columns only when a device is
        given. The card is one the model has not seen (card1 -> the unknown token), like a new customer.
        Past activity is given as counts; with v3 features the other history features follow from them.
        """
        if not self.template:
            raise ValueError("this model has no input template: run the web export first")
        f = {k: v for k, v in (fields or {}).items() if v is not None and v != ""}
        extra = sorted(set(f) - set(INPUT_FIELDS))
        if extra:
            raise ValueError(f"unknown fields: {', '.join(extra)}")
        try:
            amt = float(f.get("TransactionAmt", "nan"))
        except (TypeError, ValueError):
            amt = float("nan")
        if not (amt > 0 and np.isfinite(amt)):
            raise ValueError("TransactionAmt must be a positive amount")
        prods = self.template["products"]
        prod = str(f.get("ProductCD", "W"))
        tpl = prods.get(prod) or prods[max(prods, key=lambda k: prods[k]["rows"])]
        row = dict(tpl["transaction"])
        dev = f.get("device")
        if dev:
            if dev not in DEVICE_PRESETS:
                raise ValueError(f"unknown device: {dev}")
            row.update(tpl["identity"]); row.update(DEVICE_PRESETS[dev])
        day0 = int(self.template["t0"]) // 86400 + 1
        wd = int(f.get("weekday", day0 % 7)) % 7
        day = day0 + (wd - day0 % 7) % 7
        hour = int(np.clip(int(float(f.get("hour", 14))), 0, 23))
        addr1 = f.get("addr1")
        addr1 = np.nan if addr1 is None else (-1.0 if str(addr1) == "unknown" else float(addr1))
        row.update({
            "TransactionID": -1, "TransactionDT": day * 86400 + hour * 3600 + 1800, "TransactionAmt": amt,
            "ProductCD": prod, "card1": -1.0, "card4": f.get("card4"), "card6": f.get("card6"),
            "P_emaildomain": f.get("P_emaildomain"), "R_emaildomain": f.get("R_emaildomain"),
            "addr1": addr1, "addr2": tpl["addr2"] if not np.isnan(addr1) else np.nan,
            "dist1": float(f["dist1"]) if "dist1" in f else np.nan,
            "D1": float(f["D1"]) if "D1" in f else tpl["transaction"].get("D1", np.nan),
        })
        df = pd.DataFrame([row])
        if self.cfg.feature_set == "v3":
            n_ = lambda k: max(int(float(f.get(k, 0))), 0)  # noqa: E731
            c1 = n_("cnt_1h"); c24 = max(n_("cnt_24h"), c1); c7 = max(n_("cnt_7d"), c24)   # windows nest
            if c7 == 0:
                secs, rel, seen = np.nan, np.nan, 0.0
            else:
                secs = 3600 / (c1 + 1) if c1 else 86400 / (c24 + 1) if c24 else 7 * 86400 / (c7 + 1)
                rel, seen = 1.0, 1.0          # earlier purchases of the same size, same email and device
            for pre in ("uid", "card1"):
                df[f"{pre}_cnt_1h"], df[f"{pre}_cnt_24h"], df[f"{pre}_cnt_7d"] = float(c1), float(c24), float(c7)
                df[f"{pre}_log_secs_prev"] = np.log1p(secs)
                df[f"{pre}_amt_over_mean"] = rel
                df[f"{pre}_n_email_so_far"] = df[f"{pre}_n_device_so_far"] = seen
        return df

    @cached_property
    def token_names(self) -> list[str]:
        return self.pp.token_names


def attention_rollout(A: np.ndarray) -> np.ndarray:
    """Abnar & Zuidema (2020): average heads, add identity for the residual path, renormalise, multiply layers."""
    m = A.shape[-1]
    R = np.eye(m)
    for layer in A:
        a = 0.5 * layer.mean(0) + 0.5 * np.eye(m)
        a /= a.sum(-1, keepdims=True)
        R = a @ R
    return R


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if v is pd.NA:
        return None
    return v


def build_input_template(train: pd.DataFrame, source: str) -> dict:
    """Per ProductCD, the typical value of each column a person does not type: the median of a numeric
    column, the most common value of a categorical one, or missing when over half the rows miss it.
    Identity columns are summarised over rows that have identity. Aggregates only: no row is stored."""
    cols = [c for c in train.columns if _RAW.match(c) and c not in _TYPED]
    ident = [c for c in cols if c.startswith("id_")]
    tx = [c for c in cols if c not in ident] + ["D1"]

    def typical(g: pd.DataFrame, names: list[str]) -> dict:
        out = {}
        for c in names:
            s_ = g[c]
            if s_.isna().mean() > 0.5:
                out[c] = None
            elif pd.api.types.is_numeric_dtype(s_) and c not in ("card2", "card3", "card5", "id_13", "id_14", "id_17",
                                                                 "id_19", "id_20"):
                out[c] = round(float(s_.median()), 4)
            else:
                v = s_.mode(dropna=True).iloc[0]
                out[c] = v.item() if hasattr(v, "item") else v
        return out

    products = {}
    for prod, g in train.groupby("ProductCD", observed=True):
        gi = g[g["id_01"].notna()] if "id_01" in g else g.iloc[:0]
        products[str(prod)] = {"rows": int(len(g)), "transaction": typical(g, tx),
                               "identity": typical(gi, ident) if len(gi) >= 50 else {},
                               "addr2": float(g["addr2"].mode(dropna=True).iloc[0]) if g["addr2"].notna().any() else None}
    return {"source": source, "t0": int(train["TransactionDT"].max()), "products": products,
            "note": "typical values per product, computed from the training split (aggregates only)"}


def load_input() -> FraudLens:
    """The model that scores typed-in transactions: FRAUDLENS_INPUT_RUN_DIR if set, else the selected model."""
    import os
    d = os.environ.get("FRAUDLENS_INPUT_RUN_DIR")
    return FraudLens(d) if d else load_selected()


def load_selected() -> FraudLens:
    """The pre-registered model. FRAUDLENS_RUN=<run_id> overrides it for local previews only."""
    import os
    rid = os.environ.get("FRAUDLENS_RUN") or json.loads((ARTIFACTS / "selected.json").read_text())["run_id"]
    return FraudLens(ARTIFACTS / "models" / rid)
