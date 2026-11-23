"""Regime classification must use only rv22 strictly before t for the percentile."""

import numpy as np
import pandas as pd

from src.regimes import classify_regimes, regime_for_forecasts


def make_feat(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2001-01-01", periods=n)
    return pd.DataFrame({"rv22": rng.gamma(2.0, 1.0, n),
                         "target_date": idx.shift(1, freq="B")}, index=idx)


def test_threshold_matches_manual_percentile() -> None:
    f = make_feat()
    W = 100
    reg = classify_regimes(f, W, 80)
    for i in [W, W + 7, 250]:
        manual = np.percentile(f["rv22"].iloc[i - W: i], 80)
        assert np.isclose(reg["threshold"].iloc[i], manual)
        assert reg["stressed"].iloc[i] == (f["rv22"].iloc[i] > manual)
    assert not reg["defined"].iloc[:W].any()
    assert reg["defined"].iloc[W:].all()


def test_regime_uses_only_past() -> None:
    f = make_feat()
    W, t = 100, 180
    r1 = classify_regimes(f, W, 80)
    f2 = f.copy()
    f2.iloc[t + 1:, 0] *= 50  # alter everything after t
    r2 = classify_regimes(f2, W, 80)
    pd.testing.assert_frame_equal(r1.iloc[: t + 1], r2.iloc[: t + 1])
    # the percentile at t must not include rv22_t itself
    f3 = f.copy()
    f3.iloc[t, 0] = 1e6
    r3 = classify_regimes(f3, W, 80)
    assert r3["threshold"].iloc[t] == r1["threshold"].iloc[t]
    assert bool(r3["stressed"].iloc[t])


def test_regime_mapped_to_forecast_date() -> None:
    f = make_feat()
    reg = classify_regimes(f, 100, 80)
    m = regime_for_forecasts(reg)
    assert len(m) == 200
    assert m["date"].iloc[0] == f["target_date"].iloc[100]
    assert m["regime"].iloc[0] == ("stressed" if reg["stressed"].iloc[100] else "calm")
