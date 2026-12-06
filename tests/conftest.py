import json
from pathlib import Path

import pytest

from fraudlens import ARTIFACTS, DATA

HAVE_MODEL = (ARTIFACTS / "selected.json").exists()
HAVE_DATA = (DATA / "processed" / "val.parquet").exists()
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="no selected model yet (run `make train evaluate`)")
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
