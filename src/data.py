"""Data download (snapshot), cleaning, log returns and descriptive statistics (Table 1)."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.utils import ROOT

PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_prices(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Download daily OHLC data from Yahoo Finance (``auto_adjust=False``).

    yfinance returns MultiIndex columns ``(Price, Ticker)``; the ticker level is dropped.
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False,
                     actions=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    df = flatten_columns(df, ticker)
    # A bar dated today may be an incomplete intraday bar: keep completed days only.
    return df.loc[df.index < pd.Timestamp(date.today())]


def flatten_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Drop the ticker level from yfinance MultiIndex columns, if present."""
    if isinstance(df.columns, pd.MultiIndex):
        level = [i for i, lvl in enumerate(df.columns.levels) if ticker in lvl]
        df = df.droplevel(level[0] if level else 1, axis=1)
    df = df.loc[:, [c for c in PRICE_COLS if c in df.columns]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df


def snapshot_path(raw_dir: Path, ticker: str, download_date: date) -> Path:
    """Filename of a raw snapshot, e.g. ``GSPC_2026-11-23.csv``."""
    return raw_dir / f"{ticker.replace('^', '')}_{download_date.isoformat()}.csv"


def load_or_download(cfg: dict[str, Any], refresh: bool, logger: logging.Logger) -> tuple[
        pd.DataFrame, str]:
    """Load the pinned/newest raw snapshot, or download a new one if none exists or ``refresh``.

    Returns the raw frame and the snapshot filename.
    """
    dcfg = cfg["data"]
    raw_dir = ROOT / dcfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = dcfg["ticker"].replace("^", "")
    existing = sorted(raw_dir.glob(f"{stem}_*.csv"))
    if dcfg.get("snapshot"):
        path = raw_dir / dcfg["snapshot"]
    elif existing and not refresh:
        path = existing[-1]
    else:
        df = download_prices(dcfg["ticker"], dcfg["start"], dcfg["end"])
        path = snapshot_path(raw_dir, dcfg["ticker"], date.today())
        df.to_csv(path)
        logger.info("Downloaded %d rows -> %s", len(df), path.name)
        return df, path.name
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    logger.info("Loaded snapshot %s (%d rows)", path.name, len(df))
    return df, path.name


def clean_prices(df: pd.DataFrame, logger: logging.Logger | None = None) -> tuple[
        pd.DataFrame, dict[str, int]]:
    """Sort, de-duplicate, drop missing Close/High/Low and rows with High <= Low."""
    report: dict[str, int] = {"raw_rows": len(df)}
    df = df.sort_index()
    dup = df.index.duplicated(keep="first")
    report["duplicates"] = int(dup.sum())
    df = df.loc[~dup]
    miss = df[["Close", "High", "Low"]].isna().any(axis=1)
    report["missing_chl"] = int(miss.sum())
    df = df.loc[~miss]
    hl_inverted = df["High"] < df["Low"]
    hl_equal = df["High"] == df["Low"]
    report["high_lt_low"] = int(hl_inverted.sum())
    report["high_eq_low"] = int(hl_equal.sum())
    df = df.loc[~(hl_inverted | hl_equal)]
    report["clean_rows"] = len(df)
    if logger:
        for k, v in report.items():
            logger.info("cleaning: %s = %d", k, v)
    return df, report


def log_returns(close: pd.Series) -> pd.Series:
    """Percent log returns ``100 * ln(C_t / C_{t-1})`` (first value NaN)."""
    return 100.0 * np.log(close / close.shift(1))


def descriptive_stats(r: pd.Series) -> pd.DataFrame:
    """Table 1: descriptive statistics of daily percent log returns."""
    r = r.dropna()
    jb = stats.jarque_bera(r)
    lb_r = acorr_ljungbox(r, lags=[10, 22])
    lb_r2 = acorr_ljungbox(r**2, lags=[10, 22])
    rows = {
        "N": len(r),
        "Mean": r.mean(),
        "Std. dev.": r.std(ddof=1),
        "Min": r.min(),
        "Max": r.max(),
        "Skewness": stats.skew(r, bias=False),
        "Excess kurtosis": stats.kurtosis(r, fisher=True, bias=False),
        "Jarque-Bera stat": jb.statistic,
        "Jarque-Bera p": jb.pvalue,
        "1% quantile": np.quantile(r, 0.01),
        "5% quantile": np.quantile(r, 0.05),
        "LB Q(10) r stat": lb_r.loc[10, "lb_stat"],
        "LB Q(10) r p": lb_r.loc[10, "lb_pvalue"],
        "LB Q(22) r stat": lb_r.loc[22, "lb_stat"],
        "LB Q(22) r p": lb_r.loc[22, "lb_pvalue"],
        "LB Q(10) r2 stat": lb_r2.loc[10, "lb_stat"],
        "LB Q(10) r2 p": lb_r2.loc[10, "lb_pvalue"],
        "LB Q(22) r2 stat": lb_r2.loc[22, "lb_stat"],
        "LB Q(22) r2 p": lb_r2.loc[22, "lb_pvalue"],
    }
    out = pd.DataFrame({"S&P 500": pd.Series(rows, dtype=float)})
    out.index.name = "Statistic"
    return out
