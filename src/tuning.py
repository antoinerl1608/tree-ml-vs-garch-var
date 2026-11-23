"""One-off hyperparameter tuning on the first estimation window (time-ordered CV, pinball loss)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation import tick_loss
from src.models_ml import make_lgbm, make_qrf


def expand_grid(grid: dict[str, list]) -> list[dict[str, Any]]:
    """Cartesian product of a parameter grid."""
    keys = list(grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*grid.values())]


def _cv_qrf(X: np.ndarray, y: np.ndarray, params: dict, taus: list[float], n_splits: int,
            seed: int) -> float:
    losses = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = make_qrf(params, seed).fit(X[tr], y[tr])
        pred = np.asarray(m.predict(X[va], quantiles=list(taus))).reshape(len(va), -1)
        losses.append(np.mean([tick_loss(y[va], pred[:, j], t).mean()
                               for j, t in enumerate(taus)]))
    return float(np.mean(losses))


def _cv_lgbm(X: np.ndarray, y: np.ndarray, params: dict, tau: float, n_splits: int,
             seed: int) -> float:
    losses = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = make_lgbm(params, tau, seed).fit(X[tr], y[tr])
        losses.append(tick_loss(y[va], m.predict(X[va]), tau).mean())
    return float(np.mean(losses))


def tune(X: np.ndarray, y: np.ndarray, taus: list[float], tcfg: dict[str, Any], seed: int,
         n_jobs: int = -1, models: tuple[str, ...] = ("qrf", "lgbm")) -> tuple[
             dict[str, Any], pd.DataFrame]:
    """Grid search on (X, y) = the first estimation window.

    QRF: one configuration for all tau (loss averaged over tau). LightGBM: one configuration
    per tau (separate models). Returns (chosen hyperparameters, full CV results).
    """
    n = tcfg["n_splits"]
    chosen: dict[str, Any] = {}
    results = []
    if "qrf" in models:
        grid = expand_grid(tcfg["qrf"])
        loss = Parallel(n_jobs=n_jobs)(delayed(_cv_qrf)(X, y, g, taus, n, seed) for g in grid)
        results += [{"model": "qrf", "tau": "all", "params": g, "cv_loss": v}
                    for g, v in zip(grid, loss, strict=True)]
        chosen["qrf"] = grid[int(np.argmin(loss))]
    if "lgbm" in models:
        grid = expand_grid(tcfg["lgbm"])
        chosen["lgbm"] = {}
        for tau in taus:
            loss = Parallel(n_jobs=n_jobs)(delayed(_cv_lgbm)(X, y, g, tau, n, seed) for g in grid)
            results += [{"model": "lgbm", "tau": tau, "params": g, "cv_loss": v}
                        for g, v in zip(grid, loss, strict=True)]
            chosen["lgbm"][str(tau)] = grid[int(np.argmin(loss))]
    res = pd.DataFrame(results)
    res["params"] = res["params"].astype(str)
    return chosen, res
