import pytest

from fraudlens.challenge.commit_log import Session, canonical, h, leaf, merkle_levels, merkle_proof, verify_proof
from conftest import needs_model


def test_hash_recomputes_and_tamper_is_detected(tmp_path, monkeypatch):
    import fraudlens.challenge.commit_log as cl
    monkeypatch.setattr(cl, "LOG_DIR", tmp_path)
    s = Session()
    c = s.commit({"TransactionID": 1, "prob": 0.42, "decision": "pass"})
    assert h(canonical(c["record"]) + s.salt) == c["commit_hash"]
    assert s.verify_all() == {"verified": 1, "mismatched": []}
    lines = s.path.read_text().replace('"prob":0.42', '"prob":0.99')
    s.path.write_text(lines)
    assert s.verify_all()["mismatched"] == [c["commit_hash"]]


def test_merkle_proofs_verify_for_every_leaf():
    leaves = [leaf(t, p) for t, p in zip(range(37), [i / 37 for i in range(37)])]
    levels = merkle_levels(leaves)
    root = levels[-1][0]
    for i, lf in enumerate(leaves):
        assert verify_proof(lf, merkle_proof(levels, i), root)
    assert not verify_proof(leaf(0, 0.5), merkle_proof(levels, 0), root)


@needs_model
def test_reveal_impossible_before_commit(tmp_path, monkeypatch):
    import fraudlens.challenge.commit_log as cl
    from fraudlens.challenge import reveal as rv
    monkeypatch.setattr(cl, "LOG_DIR", tmp_path)
    s = Session()
    with pytest.raises(PermissionError):
        rv.reveal(s, "0" * 64)


@needs_model
def test_challenge_flow_over_http(client):
    sid = client.post("/api/challenge/session").json()["session_id"]
    d = client.post("/api/challenge/draw", json={"session_id": sid, "seed": 42, "mode": "enriched", "index": 0}).json()
    bad = client.post("/api/challenge/reveal", json={"session_id": sid, "commit_hash": "f" * 64})
    assert bad.status_code == 403
    c = client.post("/api/challenge/commit", json={"session_id": sid, "TransactionID": d["TransactionID"], "seed": 42,
                                                   "human_guess": "fraud", "human_confidence": 0.8}).json()
    r = client.post("/api/challenge/reveal", json={"session_id": sid, "commit_hash": c["commit_hash"]}).json()
    assert r["isFraud"] in (0, 1) and r["scoreboard"]["revealed"] == 1
    d2 = client.post("/api/challenge/draw", json={"session_id": sid, "seed": 42, "mode": "enriched", "index": 0}).json()
    assert d2["TransactionID"] == d["TransactionID"]          # seeds are reproducible
