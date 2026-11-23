"""Forecast evaluation: tick loss, VaR backtests, Diebold-Mariano and Model Confidence Set.

Convention: forecasts are tau-quantiles q_t of r_{t+1} (negative numbers), VaR_t = -q_t, and a
violation (hit) is r_{t+1} < q_t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


@dataclass
class TestResult:
    """Test statistic, p-value and degrees of freedom (NaN when not computable)."""

    stat: float
    pvalue: float
    df: float = np.nan


def tick_loss(r: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Quantile (tick/pinball) loss rho_tau(u) = u * (tau - 1{u < 0}), u = r - q."""
    u = np.asarray(r, dtype=float) - np.asarray(q, dtype=float)
    return u * (tau - (u < 0).astype(float))


def hits(r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Violation indicator 1{r_{t+1} < q_t} as integers."""
    return (np.asarray(r, dtype=float) < np.asarray(q, dtype=float)).astype(int)


def kupiec(h: np.ndarray, tau: float) -> TestResult:
    """Kupiec (1995) unconditional coverage LR test, chi2(1)."""
    h = np.asarray(h)
    T, x = len(h), int(h.sum())
    pi = x / T
    ll0 = xlogy(T - x, 1 - tau) + xlogy(x, tau)
    ll1 = xlogy(T - x, 1 - pi) + xlogy(x, pi)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult(lr, float(stats.chi2.sf(lr, 1)), 1)


def transition_counts(h: np.ndarray) -> tuple[int, int, int, int]:
    """First-order transition counts (n00, n01, n10, n11) of a 0/1 sequence."""
    h = np.asarray(h).astype(int)
    prev, cur = h[:-1], h[1:]
    return (int(((prev == 0) & (cur == 0)).sum()), int(((prev == 0) & (cur == 1)).sum()),
            int(((prev == 1) & (cur == 0)).sum()), int(((prev == 1) & (cur == 1)).sum()))


def christoffersen_ind(h: np.ndarray) -> TestResult:
    """Christoffersen (1998) independence LR test (first-order Markov), chi2(1)."""
    n00, n01, n10, n11 = transition_counts(h)
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return TestResult(lr, float(stats.chi2.sf(lr, 1)), 1)


def christoffersen_cc(h: np.ndarray, tau: float) -> TestResult:
    """Conditional coverage LR_cc = LR_uc + LR_ind, chi2(2)."""
    lr = kupiec(h, tau).stat + christoffersen_ind(h).stat
    return TestResult(lr, float(stats.chi2.sf(lr, 2)), 2)


def dq_test(h: np.ndarray, q: np.ndarray, tau: float, lags: int = 4) -> TestResult:
    """Engle-Manganelli (2004) Dynamic Quantile test.

    Regress Hit_t = 1{r<q} - tau on [1, Hit_{t-1..t-lags}, q_t]; DQ = b'X'Xb / (tau(1-tau)),
    chi2 with df = rank(X) (= lags + 2 unless the regressors are collinear, e.g. no hits).
    """
    hit = np.asarray(h, dtype=float) - tau
    q = np.asarray(q, dtype=float)
    T = len(hit)
    X = np.column_stack([np.ones(T - lags)]
                        + [hit[lags - k: T - k] for k in range(1, lags + 1)] + [q[lags:]])
    y = hit[lags:]
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ b
    dq = float(fitted @ fitted / (tau * (1 - tau)))
    df = int(np.linalg.matrix_rank(X))
    return TestResult(dq, float(stats.chi2.sf(dq, df)), df)


def newey_west_lag(T: int) -> int:
    """Default HAC truncation lag floor(4 (T/100)^(2/9))."""
    return int(math.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray,
            lag: int | None = None) -> TestResult:
    """Diebold-Mariano test of d = loss_model - loss_bench with Newey-West (Bartlett) variance.

    Negative statistic = the model has lower average loss than the benchmark. Two-sided p.
    """
    d = np.asarray(loss_model, dtype=float) - np.asarray(loss_bench, dtype=float)
    T = len(d)
    L = newey_west_lag(T) if lag is None else lag
    dc = d - d.mean()
    var = dc @ dc / T
    for k in range(1, L + 1):
        var += 2.0 * (1.0 - k / (L + 1.0)) * (dc[k:] @ dc[:-k]) / T
    if var <= 0:
        return TestResult(np.nan, np.nan, L)
    stat = d.mean() / math.sqrt(var / T)
    return TestResult(float(stat), float(2.0 * stats.norm.sf(abs(stat))), L)


def mcs(losses: pd.DataFrame, alpha: float, reps: int, block: int, seed: int) -> pd.DataFrame:
    """Model Confidence Set (Hansen et al., 2011) on a T x models loss frame.

    Stationary block bootstrap, range statistic T_R. Returns MCS p-value and membership.
    """
    from arch.bootstrap import MCS

    block = min(block, len(losses))  # only binds for tiny (smoke) subsamples
    m = MCS(losses, size=alpha, reps=reps, block_size=block, method="R",
            bootstrap="stationary", seed=np.random.default_rng(seed))
    m.compute()
    p = m.pvalues["Pvalue"].reindex(losses.columns)
    return pd.DataFrame({"mcs_p": p, "in_mcs": p.index.isin(m.included)}, index=losses.columns)


def backtest(r: np.ndarray, q: np.ndarray, tau: float, contiguous: bool, dq_lags: int = 4
             ) -> dict[str, float]:
    """All single-model statistics for one (model, tau, sample).

    Christoffersen and DQ need a contiguous series; for non-contiguous regime subsamples they
    are NaN (reported as N/A).
    """
    h = hits(r, q)
    T, x = len(h), int(h.sum())
    uc = kupiec(h, tau)
    out = {"n": T, "violations": x, "expected": tau * T, "hit_rate": x / T,
           "kupiec_stat": uc.stat, "kupiec_p": uc.pvalue,
           "tick_loss": float(tick_loss(r, q, tau).mean())}
    if contiguous:
        ind, cc, dq = christoffersen_ind(h), christoffersen_cc(h, tau), dq_test(h, q, tau, dq_lags)
        out.update({"ind_stat": ind.stat, "ind_p": ind.pvalue, "cc_stat": cc.stat,
                    "cc_p": cc.pvalue, "dq_stat": dq.stat, "dq_p": dq.pvalue, "dq_df": dq.df})
    else:
        out.update({k: np.nan for k in ("ind_stat", "ind_p", "cc_stat", "cc_p", "dq_stat",
                                         "dq_p", "dq_df")})
    return out


def load_forecasts(fdir, models: list[str]) -> pd.DataFrame:
    """Load per-model forecast files into one long frame (model, date, tau, q, r)."""
    from pathlib import Path

    frames = [pd.read_parquet(Path(fdir) / f"{m}.parquet")[["date", "tau", "q", "r"]]
              .assign(model=m) for m in models]
    fc = pd.concat(frames, ignore_index=True)
    fc["date"] = pd.to_datetime(fc["date"])
    return fc


def align(fc: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, int]:
    """Keep only (date, tau) pairs forecast by every model; return frame and #dropped rows."""
    n = fc.groupby(["date", "tau"])["model"].transform("nunique")
    keep = n == len(models)
    return fc.loc[keep].reset_index(drop=True), int((~keep).sum())


def evaluate_all(fc: pd.DataFrame, regimes: pd.DataFrame, models: list[str], bench: str,
                 ecfg: dict, seed: int, samples: tuple[str, ...] = ("full", "calm", "stressed")
                 ) -> tuple[pd.DataFrame, dict[float, pd.DataFrame]]:
    """Backtests, DM vs ``bench`` and MCS for every model x tau x sample.

    Returns the long results frame and, per tau, the date x model tick-loss frame.
    """
    fc = fc.merge(regimes[["date", "regime"]], on="date", how="left")
    rows, losses = [], {}
    for tau, g in fc.groupby("tau"):
        Q = g.pivot(index="date", columns="model", values="q")[models].sort_index()
        r = g.drop_duplicates("date").set_index("date")["r"].reindex(Q.index)
        reg = g.drop_duplicates("date").set_index("date")["regime"].reindex(Q.index)
        L = pd.DataFrame({m: tick_loss(r.to_numpy(), Q[m].to_numpy(), tau) for m in models},
                         index=Q.index)
        losses[tau] = L
        for s in samples:
            mask = np.ones(len(Q), bool) if s == "full" else (reg == s).to_numpy()
            if mask.sum() == 0:
                continue
            ms = mcs(L.loc[mask], ecfg["mcs_alpha"], ecfg["mcs_reps"], ecfg["mcs_block"], seed)
            for m in models:
                res = backtest(r.to_numpy()[mask], Q[m].to_numpy()[mask], tau,
                               contiguous=(s == "full"), dq_lags=ecfg["dq_lags"])
                dm = (dm_test(L[m].to_numpy()[mask], L[bench].to_numpy()[mask])
                      if m != bench else TestResult(np.nan, np.nan))
                rows.append({"model": m, "tau": tau, "sample": s, **res, "dm_stat": dm.stat,
                             "dm_p": dm.pvalue, "mcs_p": ms.loc[m, "mcs_p"],
                             "in_mcs": bool(ms.loc[m, "in_mcs"])})
    return pd.DataFrame(rows), losses
