import numpy as np

from conftest import needs_model


@needs_model
def test_unseen_categories_map_to_unk_and_are_counted(lens, val_rows):
    df = val_rows.drop(columns="isFraud").iloc[:50].copy()
    df["P_emaildomain"] = "never-seen-before.example"
    df["ProductCD"] = "Z"
    prepared, _ = lens.prepare(df)
    t = lens.pp.transform(prepared)
    j = lens.pp.cat_cols.index("P_emaildomain")
    assert (t["x_cat"][:, j] == 1).all()
    assert (t["n_unknown"] >= 2).all()
    out = lens.score(df)
    assert np.isfinite(out["prob"]).all()


@needs_model
def test_identity_absent_scores_with_warning(lens, val_rows):
    df = val_rows.drop(columns="isFraud").iloc[:100].copy()
    ident = [c for c in df.columns if c.startswith("id_")] + ["DeviceType", "DeviceInfo"]
    df[ident] = np.nan
    out = lens.score(df)
    assert out["warnings"].str.contains("no identity").all()
    assert np.isfinite(out["prob"]).all()
