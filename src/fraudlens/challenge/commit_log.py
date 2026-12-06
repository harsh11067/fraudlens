"""Commit-then-reveal log (app spec §3) + Merkle commitments for batch mode.

A commitment is sha256(canonical JSON of the prediction record ‖ session salt). The hash is shown
on screen before the label is read. When the session closes, the salt is published with the log,
so anyone can recompute every hash and confirm no prediction was edited after a reveal.

Batch mode commits a single Merkle root over leaves sha256("TransactionID|prob"); any single
prediction can later be proven to be part of the committed batch with a log2(n)-long proof.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

from .. import ARTIFACTS

LOG_DIR = ARTIFACTS / "challenge"


def canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def h(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def leaf(tid: int, prob: float) -> str:
    return h(f"{int(tid)}|{prob:.10f}")


def merkle_levels(leaves: list[str]) -> list[list[str]]:
    levels = [leaves[:]]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        if len(cur) % 2:
            cur = cur + [cur[-1]]
        levels.append([h(cur[i] + cur[i + 1]) for i in range(0, len(cur), 2)])
    return levels


def merkle_proof(levels: list[list[str]], index: int) -> list[dict]:
    proof = []
    for lvl in levels[:-1]:
        lv = lvl + [lvl[-1]] if len(lvl) % 2 else lvl
        sib = index ^ 1
        proof.append({"hash": lv[sib], "side": "left" if sib < index else "right"})
        index //= 2
    return proof


def verify_proof(leaf_hash: str, proof: list[dict], root: str) -> bool:
    cur = leaf_hash
    for p in proof:
        cur = h(p["hash"] + cur) if p["side"] == "left" else h(cur + p["hash"])
    return cur == root


class Session:
    """One challenge session = one salt + one append-only jsonl log."""

    def __init__(self, session_id: str | None = None):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.id = session_id or secrets.token_hex(6)
        self.path = LOG_DIR / f"{self.id}.jsonl"
        self.salt_path = LOG_DIR / f"{self.id}.salt"
        if not self.salt_path.exists():
            self.salt_path.write_text(secrets.token_hex(16))
        self.salt = self.salt_path.read_text().strip()
        self.batches: dict[str, dict] = {}

    def append(self, entry: dict):
        with open(self.path, "a") as f:
            f.write(canonical(entry) + "\n")

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def commit(self, record: dict) -> dict:
        record = {**record, "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session": self.id}
        commit_hash = h(canonical(record) + self.salt)
        self.append({"type": "commit", "record": record, "commit_hash": commit_hash})
        return {"record": record, "commit_hash": commit_hash}

    def find_commit(self, commit_hash: str) -> dict | None:
        for e in self.entries():
            if e["type"] == "commit" and e["commit_hash"] == commit_hash:
                return e
        return None

    def is_revealed(self, commit_hash: str) -> bool:
        return any(e["type"] == "reveal" and e["commit_hash"] == commit_hash for e in self.entries())

    def verify_all(self) -> dict:
        ok, bad = 0, []
        for e in self.entries():
            if e["type"] == "commit":
                if h(canonical(e["record"]) + self.salt) == e["commit_hash"]:
                    ok += 1
                else:
                    bad.append(e["commit_hash"])
        return {"verified": ok, "mismatched": bad}
