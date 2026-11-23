"""GARCH quantile formulas, FHS order statistic, fallback chain and window usage."""

import numpy as np
import pytest
from arch import arch_model

from src import models_garch as mg
from tests.sim import TRUE_PARAMS, simulate_garch_t


@pytest.mark.parametrize("nu", [4.5, 6.0, 12.0])
@pytest.mark.parametrize("tau", [0.01, 0.05])
def test_std_t_ppf_matches_arch(tau: float, nu: float) -> None:
    am = arch_model(np.zeros(10), dist="t")
    expected = float(np.ravel(am.distribution.ppf(tau, [nu]))[0])
    assert mg.std_t_ppf(tau, nu) == pytest.approx(expected, rel=1e-10)


def test_std_t_has_unit_variance() -> None:
    nu = 5.0
    u = np.linspace(1e-6, 1 - 1e-6, 400001)
    x = mg.std_t_ppf(u, nu)
    assert np.mean(x**2) == pytest.approx(1.0, rel=0.02)


def test_empirical_quantile_order_statistic() -> None:
    z = np.arange(1, 101, dtype=float)[::-1]  # 100..1
    assert mg.empirical_quantile_os(z, 0.05) == 5.0   # ceil(0.05*100)=5th smallest
    assert mg.empirical_quantile_os(z, 0.01) == 1.0
    assert mg.empirical_quantile_os(np.arange(2500.0), 0.01) == 24.0  # 25th smallest


def test_fit_recovers_and_quantile_is_negative() -> None:
    r = simulate_garch_t(2500, 0)
    fit = mg.fit_with_fallback(r, gjr=False, prev=None)
    assert fit.status == "cold"
    np.testing.assert_allclose(fit.params[[2, 3]], TRUE_PARAMS[2:4], atol=0.05)
    q = mg.quantile_param_t(fit.params, fit.sigma2_next, 0.01)
    assert q < 0
    assert len(fit.std_resid) == len(r)
    q_fhs = mg.quantile_fhs(fit.params, fit.sigma2_next, fit.std_resid, 0.01)
    assert q_fhs < 0


def test_fallback_to_previous_params(monkeypatch) -> None:
    r = simulate_garch_t(1000, 1)
    prev = mg.fit_with_fallback(r, gjr=True, prev=None).params
    monkeypatch.setattr(mg, "_try_fit", lambda am, start: None)
    fit = mg.fit_with_fallback(r, gjr=True, prev=prev)
    assert fit.status == "fallback_prev"
    np.testing.assert_allclose(fit.params, prev)
    assert np.isfinite(fit.sigma2_next)


def test_run_block_uses_only_window() -> None:
    r_all = simulate_garch_t(700, 2)
    W = 500
    dates = np.arange(700)
    targets = np.r_[r_all[1:], np.nan]
    pos = np.array([600, 601])
    fc1, par1 = mg.run_block(r_all, pos, W, [0.05], dates, targets)
    r2 = r_all.copy()
    r2[602:] = 99.0  # data after the last origin
    r2[:101] = -99.0  # data before the first window (rows < 600-W+1)
    fc2, _ = mg.run_block(r2, pos, W, [0.05], dates, targets)
    np.testing.assert_allclose(fc1["q"], fc2["q"])
    assert set(fc1["model"]) == {"garch_t", "gjr_t", "gjr_fhs"}
    assert len(par1) == 4
