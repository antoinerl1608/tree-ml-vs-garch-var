"""Step 2: daily re-estimated GARCH-t, GJR-t and GJR-FHS quantile forecasts (resumable)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.features import origin_positions  # noqa: E402
from src.models_garch import run_block  # noqa: E402
from src.utils import (  # noqa: E402
    ROOT,
    append_parquet,
    base_parser,
    load_config,
    read_parquet_or_empty,
    set_seed,
    setup_logging,
)

KEYS = ["date", "tau"]


def pending_positions(feat: pd.DataFrame, positions: np.ndarray, fdir: Path) -> np.ndarray:
    """Origins whose forecast date is not yet stored for all three GARCH models."""
    done = None
    for m in ("garch_t", "gjr_t", "gjr_fhs"):
        d = set(read_parquet_or_empty(fdir / f"{m}.parquet", ["date"])["date"])
        done = d if done is None else done & d
    tdates = feat["target_date"].to_numpy()[positions]
    return positions[~pd.Series(tdates).isin(done or set()).to_numpy()]


def contiguous_blocks(pos: np.ndarray, size: int) -> list[np.ndarray]:
    """Split positions into contiguous runs of at most ``size`` (breaks at gaps)."""
    if len(pos) == 0:
        return []
    runs = np.split(pos, np.where(np.diff(pos) != 1)[0] + 1)
    return [b for run in runs for b in np.array_split(run, max(1, int(np.ceil(len(run) / size))))]


def main() -> None:
    """Run the GARCH step."""
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.override, smoke=args.smoke)
    set_seed(cfg["seed"])
    log = setup_logging("02_garch", cfg)
    W, taus = cfg["design"]["window"], cfg["design"]["taus"]
    feat = pd.read_parquet(ROOT / cfg["data"]["processed_dir"] / "features.parquet")
    fdir = Path(cfg["paths"]["forecasts"])

    pos = origin_positions(len(feat), W, cfg["design"]["smoke_days"] if cfg["smoke"] else None)
    todo = pending_positions(feat, pos, fdir)
    blocks = contiguous_blocks(todo, cfg["garch"]["block_size"])
    log.info("W=%d: %d origins, %d pending in %d blocks", W, len(pos), len(todo), len(blocks))
    if not blocks:
        return

    r_all = feat["r"].to_numpy()
    dates = feat["target_date"].to_numpy()
    targets = feat["y"].to_numpy()
    t0 = time.time()
    jobs = (delayed(run_block)(r_all, b, W, taus, dates, targets) for b in blocks)
    par = Parallel(n_jobs=cfg["n_jobs"], return_as="generator_unordered")
    for k, (fc, params) in enumerate(par(jobs), 1):
        for m, g in fc.groupby("model"):
            append_parquet(fdir / f"{m}.parquet", g.drop(columns="model"), KEYS)
        append_parquet(fdir / "garch_params.parquet", params, ["date", "model"])
        bad = params.loc[params["status"].isin(["fallback_prev", "nonconverged", "default"])]
        for _, row in bad.iterrows():
            log.warning("%s %s: %s (%s)", row["date"].date(), row["model"], row["status"],
                        row["log"])
        log.info("block %d/%d done (%d days), %.0fs elapsed", k, len(blocks),
                 params["date"].nunique(), time.time() - t0)

    params = pd.read_parquet(fdir / "garch_params.parquet")
    log.info("fit status counts:\n%s", params.groupby(["model", "status"]).size().to_string())
    log.info("runtime %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
