"""Step 5: robustness runs (W=1000/1500, no Parkinson feature, regime pct 75/90).

Each variant reruns only the steps it changes (``robustness.steps`` in its override file) and
copies the remaining forecast files from the main run (``robustness.reuse``). All variants are
evaluated on the main run's out-of-sample dates so tick losses are comparable; the window
variants are additionally evaluated on their own (longer) out-of-sample period.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.evaluation import align, evaluate_all, load_forecasts  # noqa: E402
from src.tables import frame_to_latex  # noqa: E402
from src.utils import MODEL_LABELS, ROOT, base_parser, load_config, setup_logging  # noqa: E402

STEP_SCRIPT = {"data": "01_data.py", "garch": "02_garch.py", "ml": "03_ml.py"}


def run_steps(variant: str, steps: list[str], smoke: bool, log) -> None:
    """Run the pipeline scripts a variant needs (resumable, so re-running is cheap)."""
    for s in steps:
        cmd = [sys.executable, str(ROOT / "scripts" / STEP_SCRIPT[s]), "--override", variant]
        if smoke:
            cmd.append("--smoke")
        log.info("running %s", " ".join(cmd[1:]))
        subprocess.run(cmd, check=True, cwd=ROOT)


def copy_reused(main_fdir: Path, var_fdir: Path, reuse: list[str]) -> None:
    """Copy forecast (or regime) files the variant does not recompute from the main run."""
    for name in reuse:
        shutil.copy2(main_fdir / f"{name}.parquet", var_fdir / f"{name}.parquet")


def summarize(long: pd.DataFrame, variant: str, period: str) -> pd.DataFrame:
    """Tick loss and hit rate per model x tau x sample, wide over samples."""
    d = long.assign(variant=variant, period=period)
    return d[["variant", "period", "model", "tau", "sample", "tick_loss", "hit_rate"]]


def main() -> None:
    """Run all robustness variants and build the comparison table."""
    args = base_parser(__doc__).parse_args()
    main_cfg = load_config(args.config, args.override, smoke=args.smoke)
    log = setup_logging("05_robustness", main_cfg)
    t0 = time.time()
    models = main_cfg["garch"]["models"] + main_cfg["ml"]["models"]
    bench = main_cfg["garch"]["benchmark"]
    main_fdir = Path(main_cfg["paths"]["forecasts"])
    main_dates = set(load_forecasts(main_fdir, [bench])["date"])
    main_long = pd.read_csv(Path(main_cfg["paths"]["tables"]) / "evaluation_long.csv")
    out = [summarize(main_long, "main", "main OOS")]

    for variant in main_cfg["robustness"]["variants"]:
        cfg = load_config(args.config, [*args.override, variant], smoke=args.smoke)
        name, rcfg = cfg["run_name"], cfg["robustness"]
        fdir = Path(cfg["paths"]["forecasts"])
        copy_reused(main_fdir, fdir, rcfg["reuse"])
        run_steps(variant, rcfg["steps"], args.smoke, log)
        fc, dropped = align(load_forecasts(fdir, models), models)
        regimes = pd.read_parquet(fdir / "regimes.parquet")
        on_main = fc.loc[fc["date"].isin(main_dates)]
        long, _ = evaluate_all(on_main, regimes, models, bench, cfg["evaluation"], cfg["seed"])
        long.to_csv(Path(cfg["paths"]["tables"]) / "evaluation_long_main_dates.csv", index=False)
        out.append(summarize(long, name, "main OOS"))
        if on_main["date"].nunique() < fc["date"].nunique():
            long_all, _ = evaluate_all(fc, regimes, models, bench, cfg["evaluation"],
                                       cfg["seed"])
            long_all.to_csv(Path(cfg["paths"]["tables"]) / "evaluation_long.csv", index=False)
            out.append(summarize(long_all, name, "own OOS"))
        log.info("%s done: %d dates (%d on main OOS dates)", name, fc["date"].nunique(),
                 on_main["date"].nunique())

    res = pd.concat(out, ignore_index=True)
    tdir = Path(main_cfg["paths"]["tables"])
    res.to_csv(tdir / "table5_robustness_long.csv", index=False)
    wide = res.loc[res["period"] == "main OOS"].pivot_table(
        index=["variant", "model"], columns=["tau", "sample"], values=["tick_loss", "hit_rate"])
    wide.to_csv(tdir / "table5_robustness.csv")

    # compact LaTeX: tick loss (hit rate %) per tau x sample, main OOS dates
    variants = list(dict.fromkeys(res["variant"]))
    rows = pd.MultiIndex.from_product([variants, models], names=["variant", "model"])
    main_oos = res.loc[res["period"] == "main OOS"].set_index(["variant", "model", "tau",
                                                                "sample"])
    cells = {}
    for tau in sorted(res["tau"].unique()):
        for s in ("full", "calm", "stressed"):
            col = []
            for v, m in rows:
                key = (v, m, tau, s)
                if key in main_oos.index:
                    a, b = main_oos.loc[key, ["tick_loss", "hit_rate"]]
                    col.append(f"{a:.4f} ({100 * b:.2f})")
                else:
                    col.append("N/A")
            cells[f"tau={tau:.0%} {s}"] = col
    idx = [f"{v} / {MODEL_LABELS[m]}" for v, m in rows]
    frame_to_latex(pd.DataFrame(cells, index=idx), tdir / "table5_robustness.tex",
                   "Robustness: tick loss (hit rate in \\%) on the main out-of-sample dates",
                   "tab:robustness")
    log.info("runtime %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
