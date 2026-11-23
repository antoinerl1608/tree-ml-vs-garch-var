"""Real-time volatility regimes.

Day t is *stressed* if rv22_t exceeds the given percentile of rv22 over days t-W..t-1
(strictly before t), otherwise *calm*. The regime of the forecast for t+1 is the regime at
origin t, so it is known in real time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regime_threshold(rv22: pd.Series, window: int, percentile: float) -> pd.Series:
    """Rolling percentile of rv22 over the W days strictly before t (NaN if < W days)."""
    return rv22.shift(1).rolling(window, min_periods=window).quantile(percentile / 100.0,
                                                                      interpolation="linear")


def classify_regimes(feat: pd.DataFrame, window: int, percentile: float) -> pd.DataFrame:
    """Regime per day of the feature frame.

    Returns columns ``rv22``, ``threshold``, ``stressed`` (bool; False where undefined),
    ``defined`` (True once W prior days exist) and ``target_date``.
    """
    thr = regime_threshold(feat["rv22"], window, percentile)
    out = pd.DataFrame({"rv22": feat["rv22"], "threshold": thr,
                        "target_date": feat["target_date"]}, index=feat.index)
    out["defined"] = thr.notna()
    out["stressed"] = out["defined"] & (out["rv22"] > out["threshold"])
    return out


def regime_for_forecasts(regimes: pd.DataFrame) -> pd.DataFrame:
    """Map regimes from origin dates to forecast (target) dates: columns date, regime."""
    r = regimes.loc[regimes["defined"]]
    return pd.DataFrame({"date": r["target_date"].to_numpy(),
                         "regime": np.where(r["stressed"], "stressed", "calm")})
