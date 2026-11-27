"""Step 4 - evaluation: tick loss, VaR backtests, Diebold-Mariano, Model Confidence Set.

Convention: a forecast is the tau-quantile q_t of r_{t+1} (a negative number, VaR = -q_t) and a
violation ("hit") is r_{t+1} < q_t. Every model is evaluated on the full out-of-sample period
and separately on calm and stressed days (regime known at the forecast origin).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats
from scipy.special import xlogy

from src import report
from src.utils import MODELS

NAN2 = (np.nan, np.nan)


def tick_loss(r, q, tau: float) -> np.ndarray:
    """Quantile (pinball) loss rho_tau(u) = u * (tau - 1{u < 0}) with u = r - q."""
    u = np.asarray(r, dtype=float) - np.asarray(q, dtype=float)
    return u * (tau - (u < 0).astype(float))


def kupiec(h: np.ndarray, tau: float) -> tuple[float, float]:
    """Kupiec (1995) unconditional coverage LR test: hit rate = tau? chi2(1). 0*log(0) = 0."""
    T, x = len(h), int(h.sum())
    pi = x / T
    ll0 = xlogy(T - x, 1 - tau) + xlogy(x, tau)
    ll1 = xlogy(T - x, 1 - pi) + xlogy(x, pi)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen_ind(h: np.ndarray) -> tuple[float, float]:
    """Christoffersen (1998) independence LR test (first-order Markov chain of hits), chi2(1)."""
    n00, n01, n10, n11 = (int(c) for c in np.bincount(2 * h[:-1] + h[1:], minlength=4))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def dq_test(h: np.ndarray, q: np.ndarray, tau: float, lags: int) -> tuple[float, float, int]:
    """Engle-Manganelli (2004) Dynamic Quantile test.

    Regress Hit_t = 1{r<q} - tau on [1, Hit_{t-1..t-lags}, q_t]; DQ = b'X'Xb / (tau(1-tau)),
    chi2 with df = rank(X) (= lags + 2 unless the regressors are collinear).
    """
    hit = h - tau
    T = len(hit)
    X = np.column_stack([np.ones(T - lags)]
                        + [hit[lags - k: T - k] for k in range(1, lags + 1)] + [q[lags:]])
    b, *_ = np.linalg.lstsq(X, hit[lags:], rcond=None)
    fitted = X @ b
    dq = float(fitted @ fitted / (tau * (1 - tau)))
    df = int(np.linalg.matrix_rank(X))
    return dq, float(stats.chi2.sf(dq, df)), df


def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test of d = loss_model - loss_bench, Newey-West (Bartlett) variance with
    lag floor(4 (T/100)^(2/9)), two-sided normal p-value. Negative = model has lower loss."""
    d = loss_model - loss_bench
    T = len(d)
    L = int(math.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    dc = d - d.mean()
    var = dc @ dc / T
    for k in range(1, L + 1):
        var += 2.0 * (1.0 - k / (L + 1.0)) * (dc[k:] @ dc[:-k]) / T
    if var <= 0:
        return NAN2
    stat = d.mean() / math.sqrt(var / T)
    return float(stat), float(2.0 * stats.norm.sf(abs(stat)))


def mcs(losses: pd.DataFrame, ecfg: dict, seed: int) -> tuple[pd.Series, list]:
    """Model Confidence Set (Hansen et al., 2011): range statistic T_R, stationary bootstrap.
    Returns the MCS p-value of each model and the models kept in the set."""
    m = MCS(losses, size=ecfg["mcs_alpha"], reps=ecfg["mcs_reps"], block_size=ecfg["mcs_block"],
            method="R", bootstrap="stationary", seed=np.random.default_rng(seed))
    m.compute()
    return m.pvalues["Pvalue"], m.included


def backtest(r: np.ndarray, q: np.ndarray, tau: float, contiguous: bool, dq_lags: int) -> dict:
    """Coverage statistics for one model x tau x sample. Christoffersen and DQ need consecutive
    days, so they are NaN on the (non-contiguous) regime subsamples."""
    h = (r < q).astype(int)
    T, x = len(h), int(h.sum())
    uc = kupiec(h, tau)
    ind = christoffersen_ind(h) if contiguous else NAN2
    cc = (uc[0] + ind[0], float(stats.chi2.sf(uc[0] + ind[0], 2))) if contiguous else NAN2
    dq = dq_test(h, q, tau, dq_lags) if contiguous else (*NAN2, np.nan)
    return {"n": T, "violations": x, "expected": tau * T, "hit_rate": x / T,
            "kupiec_stat": uc[0], "kupiec_p": uc[1],
            "tick_loss": float(tick_loss(r, q, tau).mean()),
            "ind_stat": ind[0], "ind_p": ind[1], "cc_stat": cc[0], "cc_p": cc[1],
            "dq_stat": dq[0], "dq_p": dq[1], "dq_df": dq[2]}


def evaluate_all(fc: pd.DataFrame, regimes: pd.DataFrame, cfg: dict):
    """Backtests, DM vs the benchmark and MCS for every model x tau x sample (full/calm/stressed).

    Returns the long results frame and, per tau, the date x model tick-loss frame.
    """
    models, bench, ecfg = list(MODELS), cfg["garch"]["benchmark"], cfg["evaluation"]
    rows, losses = [], {}
    for tau, g in fc.groupby("tau"):
        Q = g.pivot(index="date", columns="model", values="q")[models]
        r = g.drop_duplicates("date").set_index("date")["r"].reindex(Q.index).to_numpy()
        reg = regimes.set_index("date")["regime"].reindex(Q.index).to_numpy()
        L = pd.DataFrame({m: tick_loss(r, Q[m].to_numpy(), tau) for m in models}, index=Q.index)
        losses[tau] = L
        for s in ("full", "calm", "stressed"):
            mask = np.ones(len(Q), bool) if s == "full" else reg == s
            if not mask.any():
                continue
            p_mcs, kept = mcs(L.loc[mask], ecfg, cfg["seed"])
            for m in models:
                lm = L[m].to_numpy()[mask]
                dm = dm_test(lm, L[bench].to_numpy()[mask]) if m != bench else NAN2
                rows.append({"model": m, "tau": tau, "sample": s,
                             **backtest(r[mask], Q[m].to_numpy()[mask], tau, s == "full",
                                        ecfg["dq_lags"]),
                             "dm_stat": dm[0], "dm_p": dm[1], "mcs_p": p_mcs[m],
                             "in_mcs": m in kept})
    return pd.DataFrame(rows), losses


def load(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All forecasts of a run (long: model, date, tau, q, r) and its regimes (date, regime)."""
    d = cfg["dirs"]["forecasts"]
    fc = pd.concat([pd.read_parquet(d / "garch.parquet"), pd.read_parquet(d / "ml.parquet")])
    return fc, pd.read_parquet(d / "regimes.parquet")


def run(cfg: dict) -> None:
    """Write evaluation_long.csv, Tables 2-4 and Figures 2-4."""
    fc, regimes = load(cfg)
    long, losses = evaluate_all(fc, regimes, cfg)
    long.to_csv(cfg["dirs"]["tables"] / "evaluation_long.csv", index=False)
    report.tables_2_to_4(long, cfg["dirs"]["tables"])
    report.figures_2_to_4(fc, losses, cfg)
