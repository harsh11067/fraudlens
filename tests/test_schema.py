import pandas as pd

from conftest import needs_model


@needs_model
def test_missing_required_columns_listed(client):
    csv = pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(index=False).encode()
    r = client.post("/api/score", files={"file": ("x.csv", csv, "text/csv")})
    assert r.status_code == 422
    assert "TransactionAmt" in str(r.json())


@needs_model
def test_extra_columns_ignored_and_bad_amount_rejected(client, val_rows):
    df = val_rows.drop(columns="isFraud").iloc[:200].copy()
    df["my_extra_column"] = "hello"
    df.loc[df.index[:3], "TransactionAmt"] = -5
    r = client.post("/api/score", files={"file": ("x.csv", df.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["rejected_rows"] == 3
    assert "my_extra_column" in rep["ignored_columns"]


@needs_model
def test_empty_csv(client):
    r = client.post("/api/score", files={"file": ("x.csv", b"TransactionID,TransactionAmt\n", "text/csv")})
    assert r.status_code == 400
