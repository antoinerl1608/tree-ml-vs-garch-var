"""Features, target and the rolling-origin index.

Conventions (used everywhere in the project)
---------------------------------------------
The feature frame has one row per trading day t with the features known at the close of t
and the target ``y_t = r_{t+1}``; ``target_date`` is the date of t+1.

With positions i = 0..N-1 in that frame and window W, the forecast origins are i = W..N-1.
At origin i the training pairs are rows i-W..i-1 (targets r_{i-W+1}..r_i, all known at the
close of t), and the forecast is for ``y_i`` = r_{t+1}. This module is the only place
that builds these windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["r", "rv1", "rv5", "rv22", "park"]


def build_features(prices: pd.DataFrame, rv_short: int = 5, rv_long: int = 22) -> pd.DataFrame:
    """Build features at t and target r_{t+1} from cleaned OHLC prices.

    All features are backward-looking (rolling windows ending at t). The first rows (rv_long
    not available) and the last row (no target) are dropped.
    """
    close, high, low = prices["Close"], prices["High"], prices["Low"]
    r = 100.0 * np.log(close / close.shift(1))
    df = pd.DataFrame(index=prices.index)
    df["r"] = r
    df["rv1"] = r**2
    df["rv5"] = (r**2).rolling(rv_short, min_periods=rv_short).mean()
    df["rv22"] = (r**2).rolling(rv_long, min_periods=rv_long).mean()
    df["park"] = (100.0 * np.log(high / low)) ** 2 / (4.0 * np.log(2.0))
    df["y"] = r.shift(-1)
    df["target_date"] = pd.Series(prices.index, index=prices.index).shift(-1)
    df = df.dropna(subset=FEATURES + ["y"])
    df.index.name = "date"
    return df


def origin_positions(n: int, window: int, smoke_days: int | None = None) -> np.ndarray:
    """Positions of forecast origins: W..n-1 (or only the last ``smoke_days`` of them)."""
    if n <= window:
        raise ValueError(f"need more than W={window} rows, got {n}")
    pos = np.arange(window, n)
    if smoke_days:
        pos = pos[-smoke_days:]
    return pos


def train_slice(i: int, window: int) -> slice:
    """Row slice of the training pairs for origin position ``i``: rows i-W..i-1."""
    if i < window:
        raise ValueError("origin has fewer than W previous pairs")
    return slice(i - window, i)


def garch_returns(feat: pd.DataFrame, i: int, window: int) -> np.ndarray:
    """Return window for GARCH at origin i: r at rows i-W+1..i (= training targets)."""
    return feat["r"].to_numpy()[i - window + 1: i + 1]
