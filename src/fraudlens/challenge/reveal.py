"""The only app-side code that may open the sealed answer key (app spec §3, data spec §8 rule 4).

It answers two kinds of question and nothing else:
  * sampling: which TransactionIDs to draw (stratified / fraud-enriched sampling needs labels,
    but only IDs leave this module);
  * reveal: the label of a transaction that has ALREADY been committed in the session log.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .. import ARTIFACTS
from .commit_log import Session

ANSWER_KEY = ARTIFACTS / "sealed" / "answer_key.parquet"


@lru_cache(maxsize=1)
def _key() -> pd.Series:
    return pd.read_parquet(ANSWER_KEY).set_index("TransactionID")["isFraud"]


def sample_ids(seed: int, n: int, mode: str = "random") -> list[int]:
    """random: uniform; stratified: exact test prevalence; enriched: 50% fraud / 50% legit."""
    k = _key()
    rng = np.random.default_rng(int(seed))
    ids = k.index.to_numpy()
    if mode == "random":
        out = rng.choice(ids, size=min(n, len(ids)), replace=False)
    else:
        fr, lg = ids[k.to_numpy() == 1], ids[k.to_numpy() == 0]
        n_f = n // 2 if mode == "enriched" else max(1, int(round(n * len(fr) / len(ids))))
        out = np.concatenate([rng.choice(fr, min(n_f, len(fr)), replace=False),
                              rng.choice(lg, min(n - n_f, len(lg)), replace=False)])
        rng.shuffle(out)
    return [int(x) for x in out]


def reveal(session: Session, commit_hash: str) -> dict:
    entry = session.find_commit(commit_hash)
    if entry is None:
        raise PermissionError("no such commitment: predict and commit before revealing")
    tid = int(entry["record"]["TransactionID"])
    label = int(_key().loc[tid])
    if not session.is_revealed(commit_hash):
        session.append({"type": "reveal", "commit_hash": commit_hash, "TransactionID": tid, "isFraud": label})
    return {"TransactionID": tid, "isFraud": label, "record": entry["record"]}


def reveal_batch(session: Session, root: str, ids: list[int]) -> np.ndarray:
    committed = any(e["type"] == "batch_commit" and e["root"] == root for e in session.entries())
    if not committed:
        raise PermissionError("batch root was not committed in this session")
    session.append({"type": "batch_reveal", "root": root})
    return _key().loc[ids].to_numpy()


def blind_key(seed: int, n: int, mode: str) -> pd.DataFrame:
    """Answer key for blind-file mode: handed to the professor, never loaded back by the app."""
    ids = sample_ids(seed, n, mode)
    return pd.DataFrame({"TransactionID": ids, "isFraud": _key().loc[ids].to_numpy()})


def revealed_ids(session: Session) -> set[int]:
    return {int(e["TransactionID"]) for e in session.entries() if e["type"] == "reveal"}
