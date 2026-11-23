"""Step 4: backtests, DM, MCS -> Tables 2-4 and Figures 2-4."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import figures, tables  # noqa: E402
from src.evaluation import align, evaluate_all, load_forecasts  # noqa: E402
from src.utils import base_parser, load_config, set_seed, setup_logging  # noqa: E402

NOTE_T2 = ("Hit rate: share of days with $r_{t+1} < q_t$. Kupiec: unconditional coverage "
           r"($\chi^2_1$); Ind./CC: Christoffersen independence ($\chi^2_1$) and conditional "
           r"coverage ($\chi^2_2$); DQ: Engle-Manganelli dynamic quantile test with 4 hit lags "
           r"and the forecast ($\chi^2_6$). DM: Diebold-Mariano test of tick-loss differences vs "
           "GARCH-t, Newey-West variance; negative = lower loss than GARCH-t.")
NOTE_T3 = ("Regime of the forecast for $t+1$ is the regime at origin $t$. Christoffersen and DQ "
           "tests are not reported for regime subsamples (days not contiguous). MCS: membership "
           r"of the 90\% model confidence set on tick loss, computed within each regime.")


def main() -> None:
    """Run the evaluation step."""
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.override, smoke=args.smoke)
    set_seed(cfg["seed"])
    log = setup_logging("04_evaluate", cfg)
    t0 = time.time()
    models = cfg["garch"]["models"] + cfg["ml"]["models"]
    bench, ecfg = cfg["garch"]["benchmark"], cfg["evaluation"]
    fdir, tdir, gdir = (Path(cfg["paths"][k]) for k in ("forecasts", "tables", "figures"))

    fc, dropped = align(load_forecasts(fdir, models), models)
    if dropped:
        log.warning("dropped %d forecast rows not available for all models", dropped)
    regimes = pd.read_parquet(fdir / "regimes.parquet")
    log.info("%d dates, %s to %s", fc["date"].nunique(), fc["date"].min().date(),
             fc["date"].max().date())

    long, losses = evaluate_all(fc, regimes, models, bench, ecfg, cfg["seed"])
    long.to_csv(tdir / "evaluation_long.csv", index=False)

    t2 = tables.table2(long, models)
    tables.panels_to_csv(t2, tdir / "table2_full_sample.csv")
    tables.panels_to_latex(t2, tdir / "table2_full_sample.tex",
                           "Full-sample out-of-sample backtests", "tab:backtests", NOTE_T2)
    t3 = tables.table3(long, models)
    tables.panels_to_csv(t3, tdir / "table3_regimes.csv")
    tables.panels_to_latex(t3, tdir / "table3_regimes.tex", "Backtests by volatility regime",
                           "tab:regimes", NOTE_T3)
    t4 = tables.table4(long, models)
    t4.rename_axis("Model").to_csv(tdir / "table4_ranking.csv")
    tables.frame_to_latex(t4, tdir / "table4_ranking.tex",
                          "Model ranking by average tick loss (rank, loss in parentheses)",
                          "tab:ranking", "Rank 1 = lowest average tick loss in that sample.")

    figures.figure2_zoom(fc, models, ecfg["zoom_periods"], min(cfg["design"]["taus"]), gdir)
    figures.figure3_cumviol(fc, models, min(cfg["design"]["taus"]), gdir)
    figures.figure4_rolling_loss(losses, models, bench, ecfg["rolling_window"], gdir)

    for tau, p in t2.items():
        print(f"\nTable 2, tau={tau}\n{p.to_string()}")
    print(f"\nTable 4\n{t4.to_string()}")
    log.info("runtime %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
