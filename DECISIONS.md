# Implementation decisions

Choices not fixed by the project brief, in the order they were made.

## Setup
- **Python 3.11.9**, versions pinned in `requirements.txt` as installed on 2026-11-23.
- **Output redirection.** `--smoke` writes to `outputs/smoke/<run_name>/`; robustness runs
  (`run_name != main`) write to `outputs/robustness/<run_name>/`. Data inputs are shared.
- **Config overrides.** Robustness variants are small YAML files in `configs/` that are merged
  recursively over `config.yaml` (`--override configs/w1000.yaml`).
- **LaTeX tables** are written by a small helper (booktabs) to avoid the jinja2 dependency of
  `DataFrame.to_latex`.

## Data
- **Snapshot.** Raw data is saved as `data/raw/GSPC_<download date>.csv`; later runs load the
  newest snapshot (or `data.snapshot` if pinned) and only re-download with `--refresh`.
  Main snapshot: `GSPC_2026-11-23.csv` (1990-01-02 to 2026-11-20, 9,291 rows).
- **Incomplete bar.** A row dated on the download day is dropped (could be an intraday bar).
- **Cleaning before returns.** Rows are cleaned first and returns computed on the cleaned
  series. In the snapshot no rows were removed (0 duplicates, 0 missing, 0 High<Low, 0 High==Low).
- **Table 1 sample.** All 9,290 daily returns of the cleaned series (1990-01-03 onwards),
  i.e. before dropping the 22 warm-up rows needed for rv22. Skewness and excess kurtosis use
  the bias-corrected estimators; quantiles use numpy's default (linear interpolation).
- **Feature frame.** 9,268 rows (1990-02-01 to 2026-11-19); the target of the last row is the
  return of 2026-11-20.
- **Out-of-sample (W=2500).** First origin 1999-12-23, first forecast date 1999-12-27, last
  forecast date 2026-11-20, 6,768 forecasts. At origin position i the training pairs are
  rows i-W..i-1, and the GARCH estimation window is the returns r_{i-W+1}..r_i (identical to
  the ML training targets), so all models use exactly the same information.

## Regimes
- **Threshold.** 80th percentile of rv22 over t-W..t-1 (strictly excluding t), linear
  interpolation (numpy/pandas default). Stressed if rv22_t is strictly greater.
- **Undefined before W days of history.** The first W days of the feature frame (1990-2000)
  have no regime; Figure 1 leaves them unshaded and marks the out-of-sample start. In the
  out-of-sample period (6,768 forecasts) 22.9% of days are stressed.
- **Where computed.** Regimes depend on W and the percentile, so `01_data.py` computes them per
  run and stores `regimes.parquet` (indexed by forecast date) with that run's forecasts.
  Figure 1 is drawn by `src/figures.py` (all plotting lives there).
- **Figure style.** Greyscale only; models are distinguished by line style so figures are
  readable in black and white.
