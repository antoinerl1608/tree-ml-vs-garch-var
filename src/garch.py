"""Step 2 - GARCH(1,1)-t, GJR-GARCH(1,1)-t and GJR-GARCH-FHS one-day-ahead quantile forecasts.

At origin i (day t) both GARCH models are re-estimated on the W returns r_{i-W+1}..r_i (constant
mean, Student-t errors) and the tau-quantile of r_{t+1} is
    GARCH-t, GJR-t:  q = mu + sigma_{t+1} * sqrt((nu-2)/nu) * t_nu^{-1}(tau)
    GJR-FHS:         q = mu + sigma_{t+1} * (ceil(tau*W)-th smallest standardized GJR residual)
Origins are cut into contiguous blocks that run in parallel; inside a block each fit is
warm-started from the previous day's estimates.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from scipy import stats

from src.utils import FEATURES_FILE, with_dates


def std_t_ppf(tau: float, nu: float) -> float:
    """Quantile of the unit-variance Student-t: sqrt((nu-2)/nu) * t_nu^{-1}(tau)."""
    return np.sqrt((nu - 2.0) / nu) * stats.t.ppf(tau, nu)


def _try_fit(am, start: np.ndarray | None):
    """Fit; return the result if the optimizer converged to finite values, else None."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = am.fit(disp="off", starting_values=start, show_warning=False)
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            return None
    return res if res.convergence_flag == 0 and np.all(np.isfinite(res.params)) else None


def fit(r: np.ndarray, gjr: bool, prev: np.ndarray | None) -> tuple[object, str]:
    """Estimate on window ``r``. Fallback chain: warm start (previous day's parameters) ->
    default starting values -> previous day's parameters held fixed (sigma still updated)."""
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, o=int(gjr), q=1, dist="t",
                    rescale=False)
    if prev is not None and (res := _try_fit(am, prev)) is not None:
        return res, "warm"
    if (res := _try_fit(am, None)) is not None:
        return res, "cold" if prev is None else "default"
    if prev is not None:
        return am.fix(prev), "fallback_prev"
    with warnings.catch_warnings():  # first day of a block: keep the non-converged estimate
        warnings.simplefilter("ignore")
        return am.fit(disp="off", show_warning=False), "nonconverged"


def run_block(r_all: np.ndarray, positions: np.ndarray, W: int, taus: list[float]):
    """Forecast a contiguous block of origins in order. Returns (forecast rows, fit statuses)."""
    rows, status = [], []
    prev = {False: None, True: None}
    for i in positions:
        est = {}
        for gjr in (False, True):
            res, st = fit(r_all[i - W + 1: i + 1], gjr, prev[gjr])
            prev[gjr] = res.params.to_numpy()
            sigma = math.sqrt(float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]))
            z = np.asarray(res.resid) / np.asarray(res.conditional_volatility)  # std. residuals
            est[gjr] = (prev[gjr], sigma, z)
            status.append(("gjr_t" if gjr else "garch_t", st))
        (pg, sg, _), (pj, sj, z) = est[False], est[True]
        for tau in taus:
            k = max(1, math.ceil(tau * len(z) - 1e-12))  # order statistic of the FHS quantile
            rows += [(i, "garch_t", tau, float(pg[0] + sg * std_t_ppf(tau, pg[-1]))),
                     (i, "gjr_t", tau, float(pj[0] + sj * std_t_ppf(tau, pj[-1]))),
                     (i, "gjr_fhs", tau, float(pj[0] + sj * float(np.sort(z)[k - 1])))]
    return rows, status


def run(cfg: dict) -> None:
    """Write garch.parquet (model, date, tau, q, r) and print the fit status counts."""
    feat = pd.read_parquet(FEATURES_FILE)
    W, taus = cfg["design"]["window"], cfg["design"]["taus"]
    pos = np.arange(W, len(feat))
    blocks = np.array_split(pos, math.ceil(len(pos) / cfg["garch"]["block_size"]))
    r_all = feat["r"].to_numpy()
    out = Parallel(n_jobs=cfg["n_jobs"])(delayed(run_block)(r_all, b, W, taus) for b in blocks)
    fc = pd.DataFrame([row for rows, _ in out for row in rows], columns=["i", "model", "tau", "q"])
    with_dates(fc, feat).to_parquet(cfg["dirs"]["forecasts"] / "garch.parquet", index=False)
    status = pd.DataFrame([s for _, st in out for s in st], columns=["model", "status"])
    print(f"{len(pos)} origins in {len(blocks)} blocks; fit status counts:\n"
          f"{status.value_counts().sort_index().to_string()}")
