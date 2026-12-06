import pytest

from fraudlens.challenge.commit_log import Session, canonical, h, leaf, merkle_levels, merkle_proof, verify_proof
from conftest import needs_model


def test_hash_recomputes_and_tamper_is_detected():
    s = Session()
    c = s.commit({"TransactionID": 1, "prob": 0.42, "decision": "pass"})
    assert h(canonical(c["record"]) + s.salt) == c["commit_hash"]
    assert s.verify_all() == {"verified": 1, "mismatched": []}
    s._entries[0]["record"]["prob"] = 0.99                      # edit a prediction after the fact
    assert s.verify_all()["mismatched"] == [c["commit_hash"]]


def test_token_round_trips_and_an_edited_log_is_rejected():
    s = Session()
    s.commit({"TransactionID": 7, "prob": 0.1, "decision": "pass"})
    t = s.token()
    back = Session.from_token(t)
    assert back.id == s.id and back.salt == s.salt and back.entries() == s.entries()
    assert s.salt not in t                                        # the salt never travels in the token
    forged = Session(s.id, s.entries() + [{"type": "reveal", "commit_hash": "x", "TransactionID": 7, "isFraud": 1}])
    with pytest.raises(PermissionError):                          # someone else's signature on a longer log
        Session.from_token(forged.token().rsplit(".", 1)[0] + "." + t.rsplit(".", 1)[1])
    with pytest.raises(PermissionError):
        Session.from_token(None)


def test_merkle_proofs_verify_for_every_leaf():
    leaves = [leaf(t, p) for t, p in zip(range(37), [i / 37 for i in range(37)])]
    levels = merkle_levels(leaves)
    root = levels[-1][0]
    for i, lf in enumerate(leaves):
        assert verify_proof(lf, merkle_proof(levels, i), root)
    assert not verify_proof(leaf(0, 0.5), merkle_proof(levels, 0), root)


@needs_model
def test_reveal_impossible_before_commit():
    from fraudlens.challenge import reveal as rv
    with pytest.raises(PermissionError):
        rv.reveal(Session(), "0" * 64)


@needs_model
def test_challenge_flow_over_http(client):
    s = client.post("/api/challenge/session").json()
    tok = s["token"]
    d = client.post("/api/challenge/draw", json={"seed": 42, "mode": "enriched", "index": 0}).json()
    assert client.post("/api/challenge/reveal", json={"token": tok, "commit_hash": "f" * 64}).status_code == 403
    assert client.post("/api/challenge/commit", json={"token": tok[:-4] + "0000", "TransactionID": d["TransactionID"],
                                                      "seed": 42}).status_code == 403          # edited token
    c = client.post("/api/challenge/commit", json={"token": tok, "TransactionID": d["TransactionID"], "seed": 42,
                                                   "human_guess": "fraud", "human_confidence": 0.8}).json()
    r = client.post("/api/challenge/reveal", json={"token": c["token"], "commit_hash": c["commit_hash"]}).json()
    assert r["isFraud"] in (0, 1) and r["scoreboard"]["revealed"] == 1
    again = client.post("/api/challenge/commit", json={"token": r["token"], "TransactionID": d["TransactionID"], "seed": 42,
                                                       "human_guess": "legit"})
    assert again.status_code == 409                               # no second guess after seeing the answer
    ex = client.post("/api/explain", json={"split": "test", "TransactionID": d["TransactionID"], "token": r["token"]}).json()
    assert ex["label"] == r["isFraud"]                            # the reveal unlocks the label for this session only
    ex2 = client.post("/api/explain", json={"split": "test", "TransactionID": d["TransactionID"], "token": tok}).json()
    assert ex2["label"] is None
    log = client.post("/api/challenge/log", json={"token": r["token"]}).text
    assert '"salt_disclosure"' in log and '"mismatched":[]' in log
    d2 = client.post("/api/challenge/draw", json={"seed": 42, "mode": "enriched", "index": 0}).json()
    assert d2["TransactionID"] == d["TransactionID"]              # seeds are reproducible


@needs_model
def test_batch_is_stateless_and_proofs_verify(client):
    tok = client.post("/api/challenge/session").json()["token"]
    b = client.post("/api/challenge/batch", json={"token": tok, "seed": 5, "n": 60, "sampling": "random"}).json()
    probs = b["probs"]
    assert len(probs) == 60
    # the old token never saw the commit
    assert client.post("/api/challenge/batch/reveal", json={"token": tok, "root": b["root"], "probs": probs}).status_code == 403
    # a single changed probability no longer hashes to the committed root
    bent = probs[:]; bent[3] = min(1.0, bent[3] + 1e-6)
    assert client.post("/api/challenge/batch/reveal", json={"token": b["token"], "root": b["root"], "probs": bent}).status_code == 409
    assert client.post("/api/challenge/batch/reveal", json={"token": b["token"], "root": b["root"], "probs": probs[:-1]}).status_code == 400
    from fraudlens.server import app as srv
    srv._batch.cache_clear()                                      # reveal never re-scores, so a cold instance works
    r = client.post("/api/challenge/batch/reveal", json={"token": b["token"], "root": b["root"], "probs": probs}).json()
    assert r["live"]["n"] == 60
    tid = srv._batch(5, 60, "random")["ids"][17]
    p = client.post("/api/challenge/proof", json={"token": r["token"], "root": b["root"], "TransactionID": tid, "probs": probs}).json()
    assert p["verified"] is True and p["prob"] == probs[17]
