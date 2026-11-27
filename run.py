"""Run the thesis pipeline.

    python run.py                          # data, garch, ml, evaluate (main results)
    python run.py robustness               # robustness variants + Table 5 (needs the main run)
    python run.py evaluate --override configs/w1000.yaml   # one step of one variant
"""

from __future__ import annotations

import argparse
import shutil
import time

import pandas as pd

from src import data, evaluation, garch, ml
from src.utils import MODELS, load_config, write_latex

STEPS = {"data": data.run, "garch": garch.run, "ml": ml.run, "evaluate": evaluation.run}
OUTPUT = {"data": "regimes", "garch": "garch", "ml": "ml"}  # forecast file written by each step
COLS = ["variant", "period", "model", "tau", "sample", "tick_loss", "hit_rate"]


def robustness(main_cfg: dict) -> None:
    """Each variant reruns only the steps its override file lists and copies the other forecast
    files from the main run. All variants are evaluated on the main run's out-of-sample dates
    (comparable tick losses); window variants also on their own, longer, out-of-sample period."""
    main_dir = main_cfg["dirs"]["forecasts"]
    main_dates = pd.read_parquet(main_dir / "garch.parquet", columns=["date"])["date"].unique()
    main_long = pd.read_csv(main_cfg["dirs"]["tables"] / "evaluation_long.csv")
    out = [main_long.assign(variant="main", period="main OOS")[COLS]]
    for path in main_cfg["robustness"]["variants"]:
        cfg = load_config([path])
        name, steps, tdir = cfg["run_name"], cfg["robustness"]["steps"], cfg["dirs"]["tables"]
        for step, file in OUTPUT.items():
            if step not in steps:
                shutil.copy2(main_dir / f"{file}.parquet", cfg["dirs"]["forecasts"])
        for step in steps:
            print(f"== {name}: {step}")
            STEPS[step](cfg)
        fc, regimes = evaluation.load(cfg)
        on_main = fc.loc[fc["date"].isin(main_dates)]
        long, _ = evaluation.evaluate_all(on_main, regimes, cfg)
        long.to_csv(tdir / "evaluation_long_main_dates.csv", index=False)
        out.append(long.assign(variant=name, period="main OOS")[COLS])
        if on_main["date"].nunique() < fc["date"].nunique():
            long, _ = evaluation.evaluate_all(fc, regimes, cfg)
            long.to_csv(tdir / "evaluation_long.csv", index=False)
            out.append(long.assign(variant=name, period="own OOS")[COLS])

    res = pd.concat(out, ignore_index=True)
    tdir = main_cfg["dirs"]["tables"]
    res.to_csv(tdir / "table5_robustness_long.csv", index=False)
    # LaTeX: "tick loss (hit rate %)" per variant x model and tau x sample, main OOS dates
    m = res.loc[res["period"] == "main OOS"]
    cells = m.assign(cell=[f"{a:.4f} ({100 * b:.2f})" for a, b in zip(m["tick_loss"],
                                                                     m["hit_rate"], strict=True)])
    cells = cells.pivot(index=["variant", "model"], columns=["tau", "sample"], values="cell")
    cells = cells.reindex(
        index=pd.MultiIndex.from_product([list(dict.fromkeys(res["variant"])), list(MODELS)]),
        columns=pd.MultiIndex.from_product([sorted(res["tau"].unique()),
                                            ["full", "calm", "stressed"]])).fillna("N/A")
    cells.index = [f"{v} / {MODELS[mod]}" for v, mod in cells.index]
    cells.columns = [f"tau={t:.0%} {s}" for t, s in cells.columns]
    write_latex(tdir / "table5_robustness.tex", {None: cells},
                "Robustness: tick loss (hit rate in \\%) on the main out-of-sample dates",
                "tab:robustness")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", choices=[*STEPS, "robustness"],
                        default=list(STEPS))
    parser.add_argument("--override", action="append", default=[],
                        help="YAML file whose keys override config.yaml (repeatable)")
    args = parser.parse_args()
    cfg = load_config(args.override)
    for step in args.steps:
        t0 = time.time()
        print(f"== {cfg['run_name']}: {step}")
        (robustness if step == "robustness" else STEPS[step])(cfg)
        print(f"== {step} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
