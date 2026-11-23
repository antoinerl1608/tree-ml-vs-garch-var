"""Step 3: tune (once, first window) and run QRF / LightGBM quantile forecasts (resumable)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.features import origin_positions, train_slice  # noqa: E402
from src.models_ml import quantile_crossings, retrain_groups, run_group  # noqa: E402
from src.tuning import tune  # noqa: E402
from src.utils import (  # noqa: E402
    ROOT,
    append_parquet,
    base_parser,
    load_config,
    read_parquet_or_empty,
    resolve_output_paths,
    set_seed,
    setup_logging,
)


def load_or_tune(cfg: dict, X, y, log) -> dict:
    """Load hyperparameters of this run (smoke falls back to the full run's), else tune."""
    path = Path(cfg["paths"]["tables"]) / "hyperparameters.json"
    candidates = [path]
    if cfg["smoke"]:  # prefer the full run's (same run_name) tuned values
        full_tables = resolve_output_paths({**cfg, "smoke": False})["tables"]
        candidates.insert(0, Path(full_tables) / "hyperparameters.json")
    for c in candidates:
        if c.exists():
            log.info("using hyperparameters from %s", c)
            return json.loads(c.read_text(encoding="utf-8"))["chosen"]
    W, taus = cfg["design"]["window"], cfg["design"]["taus"]
    sl = train_slice(W, W)  # training set of the first origin = first estimation window
    log.info("tuning on first window: rows %d..%d", sl.start, sl.stop - 1)
    t0 = time.time()
    chosen, res = tune(X[sl], y[sl], taus, cfg["ml"]["tuning"], cfg["seed"], cfg["n_jobs"],
                       tuple(cfg["ml"]["models"]))
    res.to_csv(Path(cfg["paths"]["tables"]) / "tuning_cv_results.csv", index=False)
    meta = {"chosen": chosen, "window_rows": [sl.start, sl.stop - 1],
            "features": cfg["ml"]["features"], "runtime_s": round(time.time() - t0, 1)}
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("tuning done in %.0fs: %s", time.time() - t0, chosen)
    return chosen


def main() -> None:
    """Run the ML step."""
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.override, smoke=args.smoke)
    set_seed(cfg["seed"])
    log = setup_logging("03_ml", cfg)
    W, taus = cfg["design"]["window"], cfg["design"]["taus"]
    mcfg = cfg["ml"]
    feat = pd.read_parquet(ROOT / cfg["data"]["processed_dir"] / "features.parquet")
    X = feat[mcfg["features"]].to_numpy()
    y = feat["y"].to_numpy()
    dates = feat["target_date"].to_numpy()
    fdir = Path(cfg["paths"]["forecasts"])

    hp = load_or_tune(cfg, X, y, log)
    pos = origin_positions(len(feat), W, cfg["design"]["smoke_days"] if cfg["smoke"] else None)
    done = None
    for m in mcfg["models"]:
        d = set(read_parquet_or_empty(fdir / f"{m}.parquet", ["date"])["date"])
        done = d if done is None else done & d
    todo = pos[~pd.Series(dates[pos]).isin(done or set()).to_numpy()]
    groups = retrain_groups(todo, W, mcfg["retrain_every"])
    log.info("%d origins, %d pending, %d retrain groups", len(pos), len(todo), len(groups))

    t0 = time.time()
    jobs = (delayed(run_group)(X, y, dates, p, s, W, taus, hp, mcfg["models"], cfg["seed"])
            for p, s in groups.items())
    par = Parallel(n_jobs=cfg["n_jobs"], return_as="generator_unordered")
    buf: list[pd.DataFrame] = []
    for k, fc in enumerate(par(jobs), 1):
        buf.append(fc)
        if k % 20 == 0 or k == len(groups):
            allfc = pd.concat(buf, ignore_index=True)
            for m, g in allfc.groupby("model"):
                append_parquet(fdir / f"{m}.parquet", g.drop(columns="model"), ["date", "tau"])
            buf = []
            log.info("%d/%d groups done, %.0fs elapsed", k, len(groups), time.time() - t0)

    rows = []
    for m in mcfg["models"]:
        fc = pd.read_parquet(fdir / f"{m}.parquet")
        cr = quantile_crossings(fc, taus)
        cr.to_csv(Path(cfg["paths"]["tables"]) / f"crossings_{m}.csv", index=False)
        rows.append({"model": m, "n_dates": fc["date"].nunique(), "crossings": len(cr)})
        log.info("%s: %d quantile crossings out of %d dates", m, len(cr), fc["date"].nunique())
    pd.DataFrame(rows).to_csv(Path(cfg["paths"]["tables"]) / "quantile_crossings.csv",
                              index=False)
    log.info("runtime %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
