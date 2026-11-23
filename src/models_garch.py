"""GARCH(1,1)-t, GJR-GARCH(1,1)-t and GJR-GARCH(1,1)-FHS one-day-ahead quantile forecasts.

Each model is re-estimated every day on the window of the last W returns (constant mean,
``rescale=False``), warm-started from the previous day's parameters. Fallback chain:
warm start -> default starting values -> previous day's parameters (fixed).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

PARAM_NAMES = ["mu", "omega", "alpha", "gamma", "beta", "nu"]


@dataclass
class FitResult:
    """Outcome of one daily estimation."""

    params: np.ndarray            # arch parameter vector (mu, omega, alpha, [gamma], beta, nu)
    sigma2_next: float            # sigma^2_{t+1|t}
    std_resid: np.ndarray         # (r_s - mu) / sigma_s over the window
    status: str                   # "warm", "default", "fallback_prev", "nonconverged"
    log: list[str] = field(default_factory=list)


def std_t_ppf(tau: float | np.ndarray, nu: float) -> float | np.ndarray:
    """Quantile of the standardized (unit-variance) Student-t: sqrt((nu-2)/nu) * t_nu^{-1}."""
    return np.sqrt((nu - 2.0) / nu) * stats.t.ppf(tau, nu)


def empirical_quantile_os(z: np.ndarray, tau: float) -> float:
    """Empirical tau-quantile as the order statistic ceil(tau * n) (1-indexed)."""
    k = max(1, math.ceil(tau * len(z) - 1e-12))
    return float(np.sort(z)[k - 1])


def make_model(r: np.ndarray, gjr: bool):
    """Constant-mean GARCH(1,1) (or GJR with o=1) with Student-t innovations."""
    return arch_model(r, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1,
                      dist="t", rescale=False)


def _summarize(res) -> tuple[float, np.ndarray]:
    sigma2 = float(res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
    z = np.asarray(res.resid) / np.asarray(res.conditional_volatility)
    return sigma2, z


def _try_fit(am, start: np.ndarray | None):
    """Fit; return the result if the optimizer converged to finite values, else None."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = am.fit(disp="off", starting_values=start, show_warning=False)
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            return None
    if res.convergence_flag != 0 or not np.all(np.isfinite(res.params)):
        return None
    return res


def fit_with_fallback(r: np.ndarray, gjr: bool, prev: np.ndarray | None) -> FitResult:
    """Estimate on window ``r`` with the warm start / default / previous-params fallback chain."""
    am = make_model(r, gjr)
    log: list[str] = []
    if prev is not None:
        res = _try_fit(am, prev)
        if res is not None:
            return FitResult(res.params.to_numpy(), *_summarize(res), "warm")
        log.append("warm start failed")
    res = _try_fit(am, None)
    if res is not None:
        return FitResult(res.params.to_numpy(), *_summarize(res),
                         "default" if prev is not None else "cold", log)
    log.append("default start failed")
    if prev is not None:
        fx = am.fix(prev)
        return FitResult(np.asarray(prev), *_summarize(fx), "fallback_prev", log)
    # No previous parameters (first day of a block): keep the non-converged estimate.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off", show_warning=False)
    log.append("no previous params: kept non-converged fit")
    return FitResult(res.params.to_numpy(), *_summarize(res), "nonconverged", log)


def quantile_param_t(params: np.ndarray, sigma2_next: float, tau: float) -> float:
    """q_t = mu + sigma_{t+1} * F^{-1}_{std-t}(tau; nu)."""
    mu, nu = params[0], params[-1]
    return float(mu + math.sqrt(sigma2_next) * std_t_ppf(tau, nu))


def quantile_fhs(params: np.ndarray, sigma2_next: float, z: np.ndarray, tau: float) -> float:
    """q_t = mu + sigma_{t+1} * empirical tau-quantile of standardized residuals."""
    return float(params[0] + math.sqrt(sigma2_next) * empirical_quantile_os(z, tau))


def param_dict(params: np.ndarray, gjr: bool) -> dict[str, float]:
    """Map an arch parameter vector to the names (mu, omega, alpha, gamma, beta, nu)."""
    if gjr:
        mu, omega, alpha, gamma, beta, nu = params
    else:
        mu, omega, alpha, beta, nu = params
        gamma = np.nan
    return dict(zip(PARAM_NAMES, [mu, omega, alpha, gamma, beta, nu], strict=True))


def run_block(r_all: np.ndarray, positions: np.ndarray, window: int, taus: list[float],
              dates: np.ndarray, targets: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast a contiguous block of origins sequentially (warm start within the block).

    ``r_all[i]`` is r_t at feature-frame position i, ``dates[i]`` the forecast date t+1 and
    ``targets[i]`` the realized r_{t+1}. Only ``r_all[i-W+1 : i+1]`` is used at origin i.
    Returns (forecasts, params) in long format.
    """
    fc_rows: list[dict] = []
    par_rows: list[dict] = []
    prev: dict[str, np.ndarray | None] = {"garch_t": None, "gjr_t": None}
    for i in positions:
        r = r_all[i - window + 1: i + 1]
        fits = {"garch_t": fit_with_fallback(r, False, prev["garch_t"]),
                "gjr_t": fit_with_fallback(r, True, prev["gjr_t"])}
        for name, fit in fits.items():
            prev[name] = fit.params
            par_rows.append({"date": dates[i], "model": name, "status": fit.status,
                             "log": "; ".join(fit.log), "sigma_next": math.sqrt(fit.sigma2_next),
                             **param_dict(fit.params, name == "gjr_t")})
        g, j = fits["garch_t"], fits["gjr_t"]
        for tau in taus:
            base = {"date": dates[i], "tau": tau, "r": targets[i]}
            fc_rows.append({**base, "model": "garch_t",
                            "q": quantile_param_t(g.params, g.sigma2_next, tau)})
            fc_rows.append({**base, "model": "gjr_t",
                            "q": quantile_param_t(j.params, j.sigma2_next, tau)})
            fc_rows.append({**base, "model": "gjr_fhs",
                            "q": quantile_fhs(j.params, j.sigma2_next, j.std_resid, tau)})
    return pd.DataFrame(fc_rows), pd.DataFrame(par_rows)
