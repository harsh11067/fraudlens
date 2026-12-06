"""Commit-then-reveal log (app spec §3) + Merkle commitments for batch mode.

A commitment is sha256(canonical JSON of the prediction record ‖ session salt). The hash is shown
on screen before the label is read. When the session closes, the salt is published with the log,
so anyone can recompute every hash and confirm no prediction was edited after a reveal.

Batch mode commits a single Merkle root over leaves sha256("TransactionID|prob"); any single
prediction can later be proven to be part of the committed batch with a log2(n)-long proof.

The server keeps no session state. The log travels with the browser as a token signed with a
server secret (HMAC-SHA256), so it works on stateless hosting and the browser cannot edit it.
The salt is derived from the same secret and the session id, so it never travels in the token.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import zlib
from functools import lru_cache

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


@lru_cache(maxsize=1)
def _secret() -> bytes:
    """FRAUDLENS_SECRET in production; locally a random secret kept under artifacts/ so tokens survive restarts."""
    env = os.environ.get("FRAUDLENS_SECRET")
    if env:
        return env.encode()
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        p = LOG_DIR / ".secret"
        if not p.exists():
            p.write_text(secrets.token_hex(32))
        return p.read_text().strip().encode()
    except OSError:              # read-only filesystem and no FRAUDLENS_SECRET: tokens last for this process only
        return secrets.token_bytes(32)


def _sign(payload: str) -> str:
    return hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()


class Session:
    """One challenge session = one salt + one append-only log, carried as a signed token."""

    def __init__(self, session_id: str | None = None, entries: list[dict] | None = None):
        self.id = session_id or secrets.token_hex(6)
        self.salt = hmac.new(_secret(), f"salt|{self.id}".encode(), hashlib.sha256).hexdigest()[:32]
        self._entries: list[dict] = list(entries or [])

    # ---- token (the whole state of a session)
    def token(self) -> str:
        payload = base64.urlsafe_b64encode(zlib.compress(canonical({"id": self.id, "entries": self._entries}).encode())).decode()
        return f"{payload}.{_sign(payload)}"

    @classmethod
    def from_token(cls, token: str | None) -> "Session":
        if not token or "." not in token:
            raise PermissionError("missing session token: start a session first")
        payload, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, _sign(payload)):
            raise PermissionError("session token signature does not match: the log was altered")
        state = json.loads(zlib.decompress(base64.urlsafe_b64decode(payload)))
        return cls(state["id"], state["entries"])

    # ---- log
    def append(self, entry: dict):
        self._entries.append(entry)

    def entries(self) -> list[dict]:
        return [dict(e) for e in self._entries]

    def commit(self, record: dict) -> dict:
        record = {**record, "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session": self.id}
        commit_hash = h(canonical(record) + self.salt)
        self.append({"type": "commit", "record": record, "commit_hash": commit_hash})
        return {"record": record, "commit_hash": commit_hash}

    def find_commit(self, commit_hash: str) -> dict | None:
        for e in self._entries:
            if e["type"] == "commit" and e["commit_hash"] == commit_hash:
                return e
        return None

    def is_revealed(self, commit_hash: str) -> bool:
        return any(e["type"] == "reveal" and e["commit_hash"] == commit_hash for e in self._entries)

    def verify_all(self) -> dict:
        ok, bad = 0, []
        for e in self._entries:
            if e["type"] == "commit":
                if h(canonical(e["record"]) + self.salt) == e["commit_hash"]:
                    ok += 1
                else:
                    bad.append(e["commit_hash"])
        return {"verified": ok, "mismatched": bad}
