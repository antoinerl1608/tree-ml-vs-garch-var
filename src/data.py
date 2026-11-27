"""Step 1 - data: raw snapshot, cleaning, features and target, real-time regimes, Table 1, Figure 1.

Conventions used in every later step
------------------------------------
The feature frame has one row per trading day t: the features known at the close of t and the
target y_t = r_{t+1} (its date is ``target_date``). Rows are addressed by position i = 0..N-1.
The forecast origins are i = W..N-1; at origin i the models may only use rows i-W..i-1 as
training pairs (targets r_{i-W+1}..r_i), so every forecast uses information up to day t only.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from src import report
from src.utils import FEATURES_FILE, ROOT, write_latex


def load_raw(cfg: dict) -> tuple[pd.DataFrame, str]:
    """Newest snapshot data/raw/GSPC_<date>.csv; downloaded from Yahoo Finance if none exists."""
    d = cfg["data"]
    raw_dir = ROOT / "data" / "raw"
    stem = d["ticker"].replace("^", "")
    snaps = sorted(raw_dir.glob(f"{stem}_*.csv"))
    if snaps:
        return pd.read_csv(snaps[-1], index_col="date", parse_dates=["date"]), snaps[-1].name
    import yfinance as yf

    df = yf.download(d["ticker"], start=d["start"], end=d["end"], auto_adjust=False,
                     progress=False, actions=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):  # yfinance returns (Price, Ticker) columns
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize().rename("date")
    df = df.loc[df.index < pd.Timestamp(date.today())]  # a bar dated today may be incomplete
    path = raw_dir / f"{stem}_{date.today().isoformat()}.csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df, path.name


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Sort by date, then drop duplicate dates, missing Close/High/Low and rows with High <= Low."""
    report_ = {"raw_rows": len(df)}
    df = df.sort_index()
    checks = {"duplicates": lambda d: d.index.duplicated(keep="first"),
              "missing_chl": lambda d: d[["Close", "High", "Low"]].isna().any(axis=1),
              "high_lt_low": lambda d: d["High"] < d["Low"],
              "high_eq_low": lambda d: d["High"] == d["Low"]}
    for name, is_bad in checks.items():
        bad = np.asarray(is_bad(df))
        report_[name] = int(bad.sum())
        df = df.loc[~bad]
    report_["clean_rows"] = len(df)
    return df, report_


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Features at t (all backward-looking) and target y = r_{t+1}; first/last rows contain NaN.

    r: percent log return, rv1/rv5/rv22: mean squared return over 1/5/22 days,
    park: Parkinson range variance (100 ln(H/L))^2 / (4 ln 2).
    """
    close = prices["Close"]
    r = 100.0 * np.log(close / close.shift(1))
    return pd.DataFrame({
        "r": r, "rv1": r**2, "rv5": (r**2).rolling(5).mean(), "rv22": (r**2).rolling(22).mean(),
        "park": (100.0 * np.log(prices["High"] / prices["Low"])) ** 2 / (4.0 * np.log(2.0)),
        "y": r.shift(-1), "target_date": prices.index.to_series().shift(-1)})


def descriptive_stats(r: pd.Series) -> pd.DataFrame:
    """Table 1: moments, Jarque-Bera, empirical quantiles and Ljung-Box tests on r and r^2."""
    jb = stats.jarque_bera(r)
    rows = {"N": len(r), "Mean": r.mean(), "Std. dev.": r.std(ddof=1), "Min": r.min(),
            "Max": r.max(), "Skewness": stats.skew(r, bias=False),
            "Excess kurtosis": stats.kurtosis(r, fisher=True, bias=False),
            "Jarque-Bera stat": jb.statistic, "Jarque-Bera p": jb.pvalue,
            "1% quantile": np.quantile(r, 0.01), "5% quantile": np.quantile(r, 0.05)}
    for name, x in (("r", r), ("r2", r**2)):
        lb = acorr_ljungbox(x, lags=[10, 22])
        for lag in (10, 22):
            rows[f"LB Q({lag}) {name} stat"] = lb.loc[lag, "lb_stat"]
            rows[f"LB Q({lag}) {name} p"] = lb.loc[lag, "lb_pvalue"]
    return pd.DataFrame({"S&P 500": pd.Series(rows, dtype=float)}).rename_axis("Statistic")


def run(cfg: dict) -> None:
    """Write features.parquet, regimes.parquet, Table 1, Figure 1 and data_summary.json."""
    raw, snapshot = load_raw(cfg)
    prices, cleaning = clean(raw)
    full = build_features(prices)
    returns = full["r"].dropna()        # Table 1 / Figure 1: all returns from day 2 on
    feat = full.dropna()                # model sample: drops 22 warm-up rows and the last row
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(FEATURES_FILE)

    # Regime at origin t: stressed if rv22_t > percentile of rv22 over t-W..t-1 (t excluded).
    # It applies to the forecast for t+1, so it is known in real time. Undefined for i < W.
    W, pct = cfg["design"]["window"], cfg["regimes"]["percentile"]
    threshold = feat["rv22"].shift(1).rolling(W).quantile(pct / 100.0)
    stressed = feat["rv22"] > threshold                      # False where threshold is NaN
    ok = threshold.notna()
    regimes = pd.DataFrame({"date": feat["target_date"][ok].to_numpy(),
                            "regime": np.where(stressed[ok], "stressed", "calm")})
    regimes.to_parquet(cfg["dirs"]["forecasts"] / "regimes.parquet", index=False)

    oos_start = feat["target_date"].iloc[W]
    report.figure1_regimes(returns, stressed, oos_start, cfg["dirs"]["figures"], pct)
    t1 = descriptive_stats(returns)
    tdir = cfg["dirs"]["tables"]
    t1.to_csv(tdir / "table1_descriptives.csv")
    write_latex(tdir / "table1_descriptives.tex", {None: t1.map(lambda v: f"{v:.4f}")},
                "Descriptive statistics of daily S\\&P 500 log returns (\\%)",
                "tab:descriptives", corner="Statistic", small=False)
    summary = {"snapshot": snapshot, "cleaning": cleaning, "n_features": len(feat),
               "oos_first_forecast_date": str(oos_start.date()), "oos_n_forecasts": len(feat) - W,
               "stressed_share_oos": float((regimes["regime"] == "stressed").mean())}
    (tdir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"snapshot {snapshot}: {len(feat)} feature rows, {len(feat) - W} forecasts from "
          f"{oos_start.date()}, stressed share {summary['stressed_share_oos']:.1%}")
