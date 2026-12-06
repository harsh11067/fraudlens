import numpy as np

from conftest import needs_model


@needs_model
def test_same_input_same_scores(lens, val_rows):
    df = val_rows.drop(columns="isFraud").iloc[:1000]
    a, b = lens.score(df), lens.score(df)
    assert np.array_equal(a["prob"].to_numpy(), b["prob"].to_numpy())


@needs_model
def test_batch_composition_does_not_change_a_row(lens, val_rows):
    df = val_rows.drop(columns="isFraud")
    one = lens.score(df.iloc[[7]])["prob"].iloc[0]
    many = lens.score(df.iloc[:2000])["prob"].iloc[7]
    assert abs(one - many) <= 1e-6


@needs_model
def test_large_file_scores_in_batches(lens):
    import pandas as pd
    from fraudlens import DATA
    big = pd.read_parquet(DATA / "processed" / "train.parquet").iloc[:60000].drop(columns="isFraud")
    out = lens.score(big)
    assert len(out) == 60000 and np.isfinite(out["prob"]).all()
