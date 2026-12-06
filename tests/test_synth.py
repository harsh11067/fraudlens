import numpy as np

from fraudlens.data.synth import simulate


def test_simulator_schema_and_uid_consistency():
    tr, tri, te, tei, hidden, _ = simulate(n_legit=4000, seed=3)
    for c in ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "addr1",
              "P_emaildomain", "C1", "C14", "D1", "D15", "M1", "M9", "V1"]:
        assert c in tr.columns
    assert "isFraud" not in te.columns and "id-01" in tei.columns
    assert tr.TransactionID.is_unique and tr.TransactionDT.is_monotonic_increasing
    assert 0.01 < tr.isFraud.mean() < 0.2
