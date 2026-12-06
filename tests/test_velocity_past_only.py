"""Data spec §6.4: velocity features use strictly earlier rows. Appending future rows changes nothing in the past."""
import numpy as np
import pandas as pd

from fraudlens.data.features import velocity_features


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "TransactionDT": np.sort(rng.integers(86400, 86400 * 20, n)),
        "TransactionAmt": rng.lognormal(3, 1, n).round(2),
        "uid": rng.choice(["a", "b", "c", "d"], n),
        "P_emaildomain": rng.choice(["x.com", "y.com", None], n),
        "DeviceInfo": rng.choice(["ios", "win"], n),
    })


def test_future_rows_do_not_change_past():
    df = _frame()
    past = df.iloc[:250]
    v_past = velocity_features(past, "uid", "u")
    v_full = velocity_features(df, "uid", "u").iloc[:250]
    pd.testing.assert_frame_equal(v_past.reset_index(drop=True), v_full.reset_index(drop=True))


def test_counts_exclude_current_row():
    df = pd.DataFrame({"TransactionDT": [100, 200, 200, 5000], "TransactionAmt": [1.0, 2.0, 3.0, 4.0],
                       "uid": ["a", "a", "a", "a"], "P_emaildomain": ["x", "x", "y", "x"], "DeviceInfo": ["d"] * 4})
    v = velocity_features(df, "uid", "u")
    assert v["u_cnt_1h"].tolist() == [0, 1, 1, 0]            # same-second rows never see each other
    assert v["u_cnt_24h"].tolist() == [0, 1, 1, 3]
    assert np.isnan(v["u_amt_over_mean"].iloc[0])
    assert v["u_n_email_so_far"].tolist() == [0, 1, 1, 2]


def test_row_order_invariance():
    df = _frame(seed=1)
    a = velocity_features(df, "uid", "u")
    shuffled = df.sample(frac=1, random_state=3)
    b = velocity_features(shuffled, "uid", "u").loc[df.index]
    pd.testing.assert_frame_equal(a, b)
