"""Quantile Regression Forest and LightGBM quantile forecasts with periodic retraining.

Retrain origins follow a global schedule p = W, W+k, W+2k, ... (k = retrain_every) in
feature-frame positions, so smoke runs reproduce the full run on their dates. A model trained
at origin p uses rows p-W..p-1 and predicts origins p..p+k-1 from each day's own features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from quantile_forest import RandomForestQuantileRegressor

from src.features import train_slice


def make_qrf(params: dict[str, Any], seed: int, n_jobs: int = 1) -> RandomForestQuantileRegressor:
    """QRF with the given hyperparameters (one model for all tau)."""
    return RandomForestQuantileRegressor(random_state=seed, n_jobs=n_jobs, **params)


def make_lgbm(params: dict[str, Any], tau: float, seed: int) -> LGBMRegressor:
    """LightGBM quantile regressor for one tau (deterministic, single thread)."""
    return LGBMRegressor(objective="quantile", alpha=tau, random_state=seed, deterministic=True,
                         force_row_wise=True, n_jobs=1, verbose=-1, **params)


def retrain_groups(positions: np.ndarray, window: int, every: int) -> dict[int, np.ndarray]:
    """Map each retrain origin p (global schedule W + k*every) to the origins it serves."""
    anchors = window + ((positions - window) // every) * every
    return {int(p): positions[anchors == p] for p in np.unique(anchors)}


def predict_group(X: np.ndarray, y: np.ndarray, p: int, serve: np.ndarray, window: int,
                  taus: list[float], hp: dict[str, Any], models: list[str],
                  seed: int) -> dict[str, np.ndarray]:
    """Train on rows p-W..p-1 and predict quantiles for origins ``serve``.

    Returns {model: array of shape (len(serve), len(taus))}.
    """
    sl = train_slice(p, window)
    Xtr, ytr, Xte = X[sl], y[sl], X[serve]
    out: dict[str, np.ndarray] = {}
    if "qrf" in models:
        qrf = make_qrf(hp["qrf"], seed).fit(Xtr, ytr)
        out["qrf"] = np.asarray(qrf.predict(Xte, quantiles=list(taus))).reshape(len(serve), -1)
    if "lgbm" in models:
        cols = [make_lgbm(hp["lgbm"][str(t)], t, seed).fit(Xtr, ytr).predict(Xte) for t in taus]
        out["lgbm"] = np.column_stack(cols)
    return out


def run_group(X: np.ndarray, y: np.ndarray, dates: np.ndarray, p: int, serve: np.ndarray,
              window: int, taus: list[float], hp: dict[str, Any], models: list[str],
              seed: int) -> pd.DataFrame:
    """Long-format forecasts (model, date, tau, q, r, train_origin) for one retrain group."""
    preds = predict_group(X, y, p, serve, window, taus, hp, models, seed)
    rows = []
    for m, arr in preds.items():
        for j, tau in enumerate(taus):
            rows.append(pd.DataFrame({"model": m, "date": dates[serve], "tau": tau,
                                      "q": arr[:, j], "r": y[serve], "train_origin": p}))
    return pd.concat(rows, ignore_index=True)


def quantile_crossings(fc: pd.DataFrame, taus: list[float]) -> pd.DataFrame:
    """Dates on which the lower-tau forecast lies above the higher-tau forecast."""
    lo, hi = min(taus), max(taus)
    w = fc.pivot_table(index="date", columns="tau", values="q")
    bad = w.loc[w[lo] > w[hi]]
    return pd.DataFrame({"date": bad.index, f"q_{lo}": bad[lo].to_numpy(),
                         f"q_{hi}": bad[hi].to_numpy()})
