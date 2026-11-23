"""Feature formulas, data cleaning and no-look-ahead tests for features and windows."""

import numpy as np
import pandas as pd
import pytest

from src.data import clean_prices, descriptive_stats, flatten_columns
from src.features import build_features, garch_returns, origin_positions, train_slice


def make_prices(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high = close * np.exp(np.abs(rng.normal(0, 0.005, n)))
    low = close * np.exp(-np.abs(rng.normal(0, 0.005, n)))
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close}, index=idx)


def test_feature_formulas() -> None:
    p = make_prices()
    f = build_features(p)
    r = 100 * np.log(p["Close"] / p["Close"].shift(1))
    t = f.index[10]
    loc = p.index.get_loc(t)
    assert f.loc[t, "r"] == pytest.approx(r.iloc[loc])
    assert f.loc[t, "rv1"] == pytest.approx(r.iloc[loc] ** 2)
    assert f.loc[t, "rv5"] == pytest.approx(np.mean(r.iloc[loc - 4: loc + 1] ** 2))
    assert f.loc[t, "rv22"] == pytest.approx(np.mean(r.iloc[loc - 21: loc + 1] ** 2))
    park = (100 * np.log(p["High"].iloc[loc] / p["Low"].iloc[loc])) ** 2 / (4 * np.log(2))
    assert f.loc[t, "park"] == pytest.approx(park)
    assert f.loc[t, "y"] == pytest.approx(r.iloc[loc + 1])
    assert f.loc[t, "target_date"] == p.index[loc + 1]


def test_rows_dropped() -> None:
    p = make_prices(80)
    f = build_features(p)
    assert f.index[0] == p.index[22]  # first 22 rows dropped
    assert f.index[-1] == p.index[-2]  # last row dropped (no target)
    assert len(f) == 80 - 23


def test_features_do_not_use_future_data() -> None:
    p = make_prices(80)
    f1 = build_features(p)
    p2 = p.copy()
    cut = p.index[50]
    p2.loc[p2.index > cut, ["High", "Low", "Close"]] *= 3.0  # alter all data after t
    f2 = build_features(p2)
    cols = ["r", "rv1", "rv5", "rv22", "park"]
    pd.testing.assert_frame_equal(f1.loc[:cut, cols], f2.loc[:cut, cols])
    # targets dated after the cut must change -- i.e. only y_t at t=cut looks forward
    assert f1.loc[cut, "y"] != f2.loc[cut, "y"]


def test_training_targets_precede_forecast_date() -> None:
    f = build_features(make_prices(200))
    W = 100
    for i in origin_positions(len(f), W):
        tr = f.iloc[train_slice(i, W)]
        assert len(tr) == W
        assert tr["target_date"].max() <= f.index[i]  # all targets known at origin t
        assert tr["target_date"].max() < f["target_date"].iloc[i]
        # GARCH window equals training targets
        np.testing.assert_allclose(garch_returns(f, i, W), tr["y"].to_numpy())


def test_origin_positions_smoke() -> None:
    assert origin_positions(1000, 500).tolist() == list(range(500, 1000))
    assert origin_positions(1000, 500, 300)[0] == 700
    with pytest.raises(ValueError):
        train_slice(10, 20)


def test_clean_prices() -> None:
    p = make_prices(30)
    p = pd.concat([p, p.iloc[[3]]])  # duplicate
    p.iloc[5, p.columns.get_loc("High")] = p.iloc[5]["Low"] * 0.9  # High < Low
    p.iloc[6, p.columns.get_loc("High")] = p.iloc[6]["Low"]  # High == Low
    p.iloc[7, p.columns.get_loc("Close")] = np.nan
    out, rep = clean_prices(p)
    assert rep == {"raw_rows": 31, "duplicates": 1, "missing_chl": 1, "high_lt_low": 1,
                   "high_eq_low": 1, "clean_rows": 27}
    assert out.index.is_monotonic_increasing


def test_flatten_multiindex() -> None:
    p = make_prices(5)
    p.columns = pd.MultiIndex.from_product([p.columns, ["^GSPC"]], names=["Price", "Ticker"])
    out = flatten_columns(p, "^GSPC")
    assert list(out.columns) == ["Open", "High", "Low", "Close"]


def test_descriptive_stats_basic() -> None:
    r = pd.Series(np.random.default_rng(1).standard_normal(5000))
    t = descriptive_stats(r)["S&P 500"]
    assert t["N"] == 5000
    assert abs(t["Mean"]) < 0.05
    assert t["Jarque-Bera p"] > 0.001
