"""Evaluation functions against hand-computed values, sign convention and GARCH-t coverage."""

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy import stats

from src import evaluation as ev
from src import models_garch as mg
from tests.sim import simulate_garch_t


def test_tick_loss_hand() -> None:
    # u = [2, -1]: 2*0.05 = 0.1 ; -1*(0.05-1) = 0.95
    np.testing.assert_allclose(ev.tick_loss([1.0, -2.0], [-1.0, -1.0], 0.05), [0.1, 0.95])
    assert ev.tick_loss([0.0], [0.0], 0.01)[0] == 0.0


def test_hits_sign_convention() -> None:
    assert ev.hits([-3.0, -1.0, -2.0], [-2.0, -2.0, -2.0]).tolist() == [1, 0, 0]


def test_kupiec_hand() -> None:
    # T=100, x=2, tau=0.05: LR = -2[98 ln .95 + 2 ln .05 - 98 ln .98 - 2 ln .02] = 2.428592
    h = np.r_[np.ones(2), np.zeros(98)]
    res = ev.kupiec(h, 0.05)
    assert res.stat == pytest.approx(2.428592, abs=1e-5)
    assert res.pvalue == pytest.approx(stats.chi2.sf(2.428592, 1), abs=1e-6)
    assert ev.kupiec(np.r_[np.ones(5), np.zeros(95)], 0.05).stat == pytest.approx(0.0)
    assert np.isfinite(ev.kupiec(np.zeros(100), 0.01).stat)  # no violations


def test_christoffersen_hand() -> None:
    # n00=4, n01=2, n10=2, n11=1 -> pi01 = pi11 = pi = 1/3 -> LR_ind = 0
    assert ev.christoffersen_ind([0, 0, 1, 1, 0, 0, 0, 1, 0, 0]).stat == pytest.approx(0.0)
    # n00=5, n01=1, n10=1, n11=2: LR = 2*(5.728628 - 4.612910) = 2.231436
    h = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    assert ev.transition_counts(h) == (5, 1, 1, 2)
    assert ev.christoffersen_ind(h).stat == pytest.approx(2.231436, abs=1e-5)
    cc = ev.christoffersen_cc(h, 0.3)
    assert cc.stat == pytest.approx(ev.kupiec(h, 0.3).stat + 2.231436, abs=1e-5)
    assert cc.df == 2


def test_dm_hand() -> None:
    d = np.array([1.0, 2.0, 3.0, 4.0])
    # lag 0: var = 1.25 -> 2.5 / sqrt(1.25/4) = 4.472136
    assert ev.dm_test(d, np.zeros(4), lag=0).stat == pytest.approx(4.472136, abs=1e-5)
    # lag 1: gamma1 = 0.3125, weight 0.5 -> var = 1.5625 -> 2.5 / 0.625 = 4.0
    res = ev.dm_test(d, np.zeros(4), lag=1)
    assert res.stat == pytest.approx(4.0)
    assert res.pvalue == pytest.approx(2 * stats.norm.sf(4.0))
    assert ev.dm_test(np.zeros(4), d, lag=1).stat == pytest.approx(-4.0)  # sign


def test_dq_correct_model_not_rejected_and_clustered_rejected() -> None:
    rng = np.random.default_rng(0)
    T, tau = 5000, 0.05
    q = np.full(T, stats.norm.ppf(tau)) + rng.normal(0, 0.01, T)
    r = rng.standard_normal(T)
    assert ev.dq_test(ev.hits(r, q), q, tau).pvalue > 0.01
    h = np.zeros(T, dtype=int)
    for s in range(0, T, 100):
        h[s: s + 5] = 1  # 5% hit rate but perfectly clustered
    res = ev.dq_test(h, q, tau)
    assert res.df == 6 and res.pvalue < 1e-6


def test_sign_convention_normal() -> None:
    r = np.random.default_rng(42).standard_normal(200_000)
    q = np.full_like(r, stats.norm.ppf(0.05))
    assert ev.hits(r, q).mean() == pytest.approx(0.05, abs=0.002)
    assert (q < 0).all()


def test_mcs_excludes_bad_model() -> None:
    rng = np.random.default_rng(1)
    base = rng.exponential(1.0, 1000)
    losses = pd.DataFrame({"good": base, "good2": base + rng.normal(0, 0.01, 1000),
                           "bad": base + 0.5})
    out = ev.mcs(losses, 0.10, 500, 10, 42)
    assert out.loc["good", "in_mcs"] and not out.loc["bad", "in_mcs"]


def _garch_t_rolling_hits(seed: int, W: int = 1000, n_oos: int = 1000, refit: int = 100,
                          tau: float = 0.05) -> np.ndarray:
    """Rolling GARCH-t forecasts on a simulated path (refit every ``refit`` days for speed)."""
    r = simulate_garch_t(W + n_oos + 1, seed)
    h = []
    for start in range(W, W + n_oos, refit):
        fit = mg.fit_with_fallback(r[start - W + 1: start + 1], False, None)
        mu, omega, alpha, beta, nu = fit.params
        seg = r[start - W + 1: start + refit + 1]
        sig = np.asarray(arch_model(seg, dist="t", rescale=False).fix(fit.params)
                         .conditional_volatility)
        for i in range(start, min(start + refit, W + n_oos)):
            j = i - (start - W + 1)  # index of r_i in seg
            s2 = omega + alpha * (seg[j] - mu) ** 2 + beta * sig[j] ** 2
            q = mu + np.sqrt(s2) * mg.std_t_ppf(tau, nu)
            h.append(int(r[i + 1] < q))
    return np.array(h)


def test_garch_t_passes_kupiec_on_simulated_data() -> None:
    passes = [ev.kupiec(_garch_t_rolling_hits(s), 0.05).pvalue > 0.05 for s in range(10)]
    assert sum(passes) >= 8


def test_backtest_regime_na() -> None:
    r = np.random.default_rng(3).standard_normal(500)
    q = np.full(500, -1.645)
    full = ev.backtest(r, q, 0.05, contiguous=True)
    sub = ev.backtest(r, q, 0.05, contiguous=False)
    assert np.isfinite(full["cc_p"]) and np.isnan(sub["cc_p"]) and np.isnan(sub["dq_p"])
    assert full["hit_rate"] == sub["hit_rate"]
