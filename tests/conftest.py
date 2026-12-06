import json
from pathlib import Path

import pytest

from fraudlens import ARTIFACTS, DATA



def _have_model() -> bool:
    """selected.json is committed, but weights, data and the sealed split are not: a fresh clone has none of them."""
    sel = ARTIFACTS / "selected.json"
    if not sel.exists():
        return False
    run = ARTIFACTS / "models" / json.loads(sel.read_text())["run_id"]
    return all(p.exists() for p in (run / "model.pt", run / "calibrator.pkl", DATA / "processed" / "val.parquet",
                                    ARTIFACTS / "sealed" / "answer_key.parquet"))


HAVE_MODEL = _have_model()
HAVE_DATA = (DATA / "processed" / "val.parquet").exists()
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="no trained model, data or sealed split here (run `make all`)")
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="no processed data yet (run `make data`)")


@pytest.fixture(scope="session")
def lens():
    from fraudlens.predict import load_selected
    return load_selected()


@pytest.fixture(scope="session")
def val_rows():
    import pandas as pd
    return pd.read_parquet(DATA / "processed" / "val.parquet").iloc[:3000]


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from fraudlens.server.app import app
    return TestClient(app)
