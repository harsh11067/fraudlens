"""Data spec §8 rule 4: the answer key is opened only by evaluate.py and reveal.py; labels never enter the model."""
import re
from pathlib import Path

import pandas as pd
import pytest

from fraudlens import ROOT
from fraudlens.data.preprocess import Preprocessor
from conftest import needs_model

ALLOWED_READERS = {"src/fraudlens/evaluation/evaluate.py", "src/fraudlens/challenge/reveal.py"}
WRITER = {"src/fraudlens/data/build_splits.py"}          # creates the sealed files, never reads them back


def test_answer_key_referenced_only_by_allowed_modules():
    offenders = []
    for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "web" / "src").rglob("*.ts*")):
        rel = str(p.relative_to(ROOT))
        text = p.read_text()
        if re.search(r"answer_key", text) and rel not in ALLOWED_READERS | WRITER:
            # the server may call reveal.* but must never name the file itself
            if "answer_key.parquet" in text or "ANSWER_KEY" in text:
                offenders.append(rel)
    assert not offenders, f"answer key referenced outside allowed modules: {offenders}"


def test_predict_does_not_import_reveal():
    src = (ROOT / "src/fraudlens/predict.py").read_text()
    assert "reveal" not in src and "answer_key" not in src


def test_transform_refuses_label():
    df = pd.DataFrame({"TransactionAmt": [1.0], "isFraud": [1]})
    pp = Preprocessor(feature_set="base")
    with pytest.raises(ValueError):
        pp.transform(df)


@needs_model
def test_score_refuses_label(lens, val_rows):
    with pytest.raises(ValueError):
        lens.score(val_rows.iloc[:5])                       # still carries isFraud


@needs_model
def test_csv_labels_are_withheld(client, val_rows):
    csv = val_rows.iloc[:300].to_csv(index=False).encode()
    r = client.post("/api/score", files={"file": ("x.csv", csv, "text/csv")})
    assert r.status_code == 200, r.text
    assert r.json()["report"]["labels_withheld"] is True
