"""Step 3 - Quantile Regression Forest and LightGBM quantile forecasts.

Hyperparameters are tuned once, on the first estimation window (rows 0..W-1), by grid search
with expanding-window time-series CV and the pinball (tick) loss. The models are then retrained
every k = retrain_every days at origins p = W, W+k, ... on rows p-W..p-1, and each model
predicts origins p..p+k-1 from each day's own features.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from quantile_forest import RandomForestQuantileRegressor
from sklearn.model_selection import TimeSeriesSplit

from src.evaluation import tick_loss
from src.utils import FEATURES_FILE, with_dates


def predict(model: str, params, taus: list[float], Xtr, ytr, Xte, seed: int) -> np.ndarray:
    """Fit on (Xtr, ytr) and return tau-quantile predictions for Xte, shape (len(Xte), len(taus)).

    QRF: one forest (``params`` a dict) gives all quantiles of one weighted distribution.
    LightGBM: one model per tau (``params`` a list of dicts aligned with ``taus``).
    """
    if model == "qrf":
        qrf = RandomForestQuantileRegressor(random_state=seed, n_jobs=1, **params).fit(Xtr, ytr)
        return np.asarray(qrf.predict(Xte, quantiles=list(taus))).reshape(len(Xte), -1)
    return np.column_stack([
        LGBMRegressor(objective="quantile", alpha=t, random_state=seed, deterministic=True,
                      force_row_wise=True, n_jobs=1, verbose=-1, **p).fit(Xtr, ytr).predict(Xte)
        for t, p in zip(taus, params, strict=True)])


def cv_loss(model: str, params, taus: list[float], X, y, n_splits: int, seed: int) -> float:
    """Mean pinball loss over the validation folds (and over taus) of an expanding-window CV."""
    losses = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        pred = predict(model, params, taus, X[tr], y[tr], X[va], seed)
        losses.append(np.mean([tick_loss(y[va], pred[:, j], t).mean()
                               for j, t in enumerate(taus)]))
    return float(np.mean(losses))


def tune(X, y, taus: list[float], tcfg: dict, seed: int, n_jobs: int) -> tuple[dict, pd.DataFrame]:
    """Grid search. QRF: one configuration for both taus (loss averaged over taus).
    LightGBM: a separate search per tau. Returns (chosen hyperparameters, all CV results)."""
    def grid(g: dict) -> list[dict]:
        return [dict(zip(g, v, strict=True)) for v in itertools.product(*g.values())]

    jobs = ([("qrf", "all", g, taus) for g in grid(tcfg["qrf"])]
            + [("lgbm", t, g, [t]) for t in taus for g in grid(tcfg["lgbm"])])
    loss = Parallel(n_jobs=n_jobs)(
        delayed(cv_loss)(m, g if m == "qrf" else [g], ts, X, y, tcfg["n_splits"], seed)
        for m, _, g, ts in jobs)
    res = pd.DataFrame({"model": [j[0] for j in jobs], "tau": [j[1] for j in jobs],
                        "params": [str(j[2]) for j in jobs], "cv_loss": loss})

    def best(model: str, tau) -> dict:  # first configuration with the lowest CV loss
        return jobs[res.loc[(res["model"] == model) & (res["tau"] == tau), "cv_loss"].idxmin()][2]

    return {"qrf": best("qrf", "all"), "lgbm": {str(t): best("lgbm", t) for t in taus}}, res


def forecast_group(X, y, serve: np.ndarray, W: int, taus, hp: dict, seed: int) -> pd.DataFrame:
    """Train both models at origin p = serve[0] on rows p-W..p-1 and predict origins ``serve``."""
    p = serve[0]
    args = (X[p - W:p], y[p - W:p], X[serve], seed)
    preds = {"qrf": predict("qrf", hp["qrf"], taus, *args),
             "lgbm": predict("lgbm", [hp["lgbm"][str(t)] for t in taus], taus, *args)}
    return pd.concat([pd.DataFrame({"i": serve, "model": m, "tau": t, "q": a[:, j]})
                      for m, a in preds.items() for j, t in enumerate(taus)])


def run(cfg: dict) -> None:
    """Tune, forecast, write ml.parquet, hyperparameters.json, tuning CV results, crossings."""
    feat = pd.read_parquet(FEATURES_FILE)
    W, taus, mcfg = cfg["design"]["window"], cfg["design"]["taus"], cfg["ml"]
    X, y = feat[mcfg["features"]].to_numpy(), feat["y"].to_numpy()
    tdir = cfg["dirs"]["tables"]

    hp, cv = tune(X[:W], y[:W], taus, mcfg["tuning"], cfg["seed"], cfg["n_jobs"])
    cv.to_csv(tdir / "tuning_cv_results.csv", index=False)
    (tdir / "hyperparameters.json").write_text(json.dumps(hp, indent=2), encoding="utf-8")
    print(f"chosen hyperparameters: {hp}")

    k, n = mcfg["retrain_every"], len(feat)
    groups = [np.arange(p, min(p + k, n)) for p in range(W, n, k)]
    fc = pd.concat(Parallel(n_jobs=cfg["n_jobs"])(
        delayed(forecast_group)(X, y, g, W, taus, hp, cfg["seed"]) for g in groups))
    fc = with_dates(fc, feat)
    fc.to_parquet(cfg["dirs"]["forecasts"] / "ml.parquet", index=False)

    # Quantile crossings (1% forecast above the 5% forecast) are counted, never corrected.
    w = fc.pivot_table(index=["model", "date"], columns="tau", values="q")
    cross = pd.DataFrame({"model": ["qrf", "lgbm"]})
    cross["n_dates"] = [w.loc[m].shape[0] for m in cross["model"]]
    cross["crossings"] = [int((w.loc[m][min(taus)] > w.loc[m][max(taus)]).sum())
                          for m in cross["model"]]
    cross.to_csv(tdir / "quantile_crossings.csv", index=False)
    print(f"{len(groups)} retrain groups; quantile crossings:\n{cross.to_string(index=False)}")
