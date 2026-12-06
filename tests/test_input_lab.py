"""Typed-in transactions (Input lab): validated, scored by the one inference path, never labelled."""
from conftest import needs_model


@needs_model
def test_typed_transaction_is_scored_and_explained(client):
    opts = client.get("/api/input/options").json()
    assert opts["available"] and opts["device"]
    f = {"TransactionAmt": 120.5, "ProductCD": opts["ProductCD"][0], "card4": "visa", "card6": "debit",
         "P_emaildomain": opts["P_emaildomain"][0], "device": opts["device"][0], "hour": 3}
    ex = client.post("/api/explain", json={"fields": f}).json()
    assert 0 <= ex["prob"] <= 1 and ex["label"] is None and ex["hypothetical"] is True
    assert ex["features"]["hour"] == 3 and ex["features"]["TransactionAmt"] == 120.5
    sf = client.post("/api/surface", json={"fields": f}).json()
    assert len(sf["prob"]) == 40 and len(sf["prob"][0]) == 24
    assert "path" in client.post("/api/counterfactual", json={"fields": f}).json()


@needs_model
def test_typed_transaction_matches_batch_scoring(lens):
    row = lens.row_from_fields({"TransactionAmt": 75, "ProductCD": "W", "cnt_1h": 3, "cnt_24h": 9})
    assert abs(lens.explain(row)["prob"] - float(lens.score(row)["prob"].iloc[0])) < 1e-9


@needs_model
def test_bad_input_is_refused_with_a_reason(client):
    for f, word in [({"TransactionAmt": -1}, "positive"), ({"TransactionAmt": 5, "pin": "1234"}, "unknown fields"),
                    ({"TransactionAmt": 5, "device": "fax machine"}, "unknown device")]:
        r = client.post("/api/explain", json={"fields": f})
        assert r.status_code == 422 and word in r.json()["detail"]
