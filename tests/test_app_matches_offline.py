"""Evaluation protocol S5: the app's inference path reproduces the offline sealed-test scores."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from fraudlens import ARTIFACTS
from conftest import needs_model


@needs_model
def test_app_scores_equal_offline(lens):
    sel = json.loads((ARTIFACTS / "selected.json").read_text())
    off_p = ARTIFACTS / "models" / sel["run_id"] / "test_scores.parquet"
    if not off_p.exists():
        pytest.skip("sealed test not evaluated yet")
    off = pd.read_parquet(off_p)
    test_x = pd.read_parquet(ARTIFACTS / "sealed" / "test_X.parquet")
    live = lens.score(test_x)
    assert (live["TransactionID"].to_numpy() == off["TransactionID"].to_numpy()).all()
    diff = np.abs(live["prob"].to_numpy() - off["prob"].to_numpy())
    card = json.loads((ARTIFACTS / "models" / sel["run_id"] / "model_card.json").read_text())
    same_device = torch.cuda.is_available() == ("NVIDIA" in card.get("hardware", ""))
    if same_device:
        assert diff.max() <= 1e-6
    else:
        # GPU-scored offline, CPU-scored here (or the reverse): float kernels differ in the last bits. The hosted
        # copy runs on CPU, so bound the gap and require the same decision away from the threshold.
        assert diff.max() <= 1e-3
        t = lens.th["t_f1"]
        clear = np.abs(off["prob"].to_numpy() - t) > 1e-3
        assert ((live["prob"].to_numpy() >= t) == (off["prob"].to_numpy() >= t))[clear].all()


@needs_model
def test_server_explain_matches_offline(client):
    sel = json.loads((ARTIFACTS / "selected.json").read_text())
    off_p = ARTIFACTS / "models" / sel["run_id"] / "test_scores.parquet"
    if not off_p.exists():
        pytest.skip("sealed test not evaluated yet")
    off = pd.read_parquet(off_p).sample(5, random_state=0)
    for tid, p in zip(off["TransactionID"], off["prob"]):
        r = client.post("/api/explain", json={"split": "test", "TransactionID": int(tid)})
        assert r.status_code == 200, r.text
        assert abs(r.json()["prob"] - p) <= 1e-5
        assert r.json()["label"] is None                    # sealed rows never show labels unless revealed
