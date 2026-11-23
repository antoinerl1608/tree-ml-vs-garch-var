"""ML retraining schedule, no look-ahead in training sets, tuning and crossings."""

import numpy as np
import pandas as pd

from src.models_ml import predict_group, quantile_crossings, retrain_groups
from src.tuning import expand_grid, tune

HP = {"qrf": {"n_estimators": 50, "min_samples_leaf": 10, "max_features": 2},
      "lgbm": {"0.05": {"num_leaves": 4, "n_estimators": 50, "learning_rate": 0.05,
                        "min_child_samples": 20}}}


def make_xy(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    y = X[:, 0] + rng.standard_normal(n)
    return X, y


def test_retrain_schedule_global() -> None:
    W, k = 100, 22
    g = retrain_groups(np.arange(100, 200), W, k)
    assert list(g) == [100, 122, 144, 166, 188]
    assert g[188].tolist() == list(range(188, 200))
    # smoke subset starting mid-cycle trains at the same anchor as the full run
    g2 = retrain_groups(np.arange(130, 200), W, k)
    assert list(g2)[0] == 122 and g2[122].tolist() == list(range(130, 144))
    for p, serve in g.items():
        assert (serve >= p).all() and (serve < p + k).all()


def test_training_set_never_contains_future_targets() -> None:
    """Altering y at or after the retrain origin must not change the forecasts."""
    X, y = make_xy()
    W, p = 200, 300
    serve = np.arange(300, 322)
    a = predict_group(X, y, p, serve, W, [0.05], HP, ["qrf", "lgbm"], 42)
    y2 = y.copy()
    y2[p:] += 100.0  # y[p] = r_{t+1} at origin p, unknown at p
    y2[: p - W] -= 100.0  # also outside the window on the left
    b = predict_group(X, y2, p, serve, W, [0.05], HP, ["qrf", "lgbm"], 42)
    for m in a:
        np.testing.assert_allclose(a[m], b[m])


def test_deterministic_with_seed() -> None:
    X, y = make_xy()
    serve = np.arange(300, 310)
    a = predict_group(X, y, 300, serve, 200, [0.05], HP, ["qrf", "lgbm"], 42)
    b = predict_group(X, y, 300, serve, 200, [0.05], HP, ["qrf", "lgbm"], 42)
    for m in a:
        np.testing.assert_array_equal(a[m], b[m])


def test_tune_returns_grid_member() -> None:
    X, y = make_xy(300)
    tcfg = {"n_splits": 3,
            "qrf": {"n_estimators": [30], "min_samples_leaf": [5, 50], "max_features": [1]},
            "lgbm": {"num_leaves": [4], "min_child_samples": [20], "learning_rate": [0.05],
                     "n_estimators": [20, 60]}}
    chosen, res = tune(X, y, [0.01, 0.05], tcfg, 42, n_jobs=1)
    assert chosen["qrf"] in expand_grid(tcfg["qrf"])
    assert set(chosen["lgbm"]) == {"0.01", "0.05"}
    assert len(res) == 2 + 2 * 2


def test_crossings_counted_not_fixed() -> None:
    fc = pd.DataFrame({"date": [1, 1, 2, 2], "tau": [0.01, 0.05, 0.01, 0.05],
                       "q": [-2.0, -1.0, -0.5, -1.0]})
    cr = quantile_crossings(fc, [0.01, 0.05])
    assert cr["date"].tolist() == [2]
    assert fc["q"].tolist() == [-2.0, -1.0, -0.5, -1.0]
