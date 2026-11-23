"""Seeded simulators shared by tests."""

import numpy as np
from arch.univariate import GARCH, ConstantMean, StudentsT

TRUE_PARAMS = [0.05, 0.02, 0.08, 0.90, 6.0]  # mu, omega, alpha, beta, nu


def simulate_garch_t(n: int, seed: int, params: list[float] | None = None) -> np.ndarray:
    """Simulate a constant-mean GARCH(1,1)-t path of length ``n`` (seeded)."""
    dist = StudentsT(seed=np.random.default_rng(seed))
    am = ConstantMean(None, volatility=GARCH(1, 0, 1), distribution=dist)
    return am.simulate(params or TRUE_PARAMS, n, burn=500)["data"].to_numpy()
