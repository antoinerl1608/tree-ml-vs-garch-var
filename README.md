# ML vs conventional models for forecasting downside tail risk (VaR)

Empirical pipeline for the thesis *Machine Learning versus Conventional Models for Forecasting
Downside Tail Risk: Out-of-Sample Evidence across Market Regimes*.

Rolling one-day-ahead 1% and 5% quantile (VaR) forecasts for the S&P 500 from GARCH-t, GJR-t,
GJR-FHS, Quantile Regression Forest and LightGBM, evaluated in full sample and by volatility regime.

> **Status: work in progress.** The main results (Tables 1-4, Figures 1-4) are produced by the
> code below; the robustness checks (Table 5) and the written thesis are not finished yet.

## Research proposal

The motivation, research questions, data and methodology are described in the
[research proposal (PDF)](docs/Research_Proposal.pdf). In short, the thesis asks whether
tree-based machine learning (QRF, LightGBM) forecasts 1% and 5% Value-at-Risk better than
GARCH-type models, and whether the ranking changes between calm and stressed market regimes
defined in real time. The code follows the proposal's design: S&P 500 from 1990, a rolling
window of 2,500 days, daily re-estimated GARCH models, ML models retrained every 22 days, and
robustness checks with other windows, without the high-low range feature and with other regime
thresholds.

## Install and run

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

python run.py                   # main results: data -> garch -> ml -> evaluate  (~20 min, 8 cores)
python run.py robustness        # robustness variants and Table 5 (needs the main run)
python run.py evaluate          # any single step, e.g. after changing a table
```

All parameters are in `config.yaml`; implementation choices are documented in `DECISIONS.md`.

## Files

| File | What it does | Outputs |
|---|---|---|
| `run.py` | command line, runs the steps in order; robustness runs and Table 5 | `table5_*` |
| `src/utils.py` | config loading, output folders, model names, LaTeX table writer | |
| `src/data.py` | step 1: data, features, regimes, Table 1, Figure 1 | `features.parquet`, `regimes.parquet` |
| `src/garch.py` | step 2: GARCH-t, GJR-t, GJR-FHS forecasts | `garch.parquet` |
| `src/ml.py` | step 3: tuning, QRF and LightGBM forecasts | `ml.parquet`, `hyperparameters.json` |
| `src/evaluation.py` | step 4: tick loss, backtests, DM, MCS | `evaluation_long.csv` |
| `src/report.py` | Tables 2-4 and Figures 1-4 | `outputs/tables`, `outputs/figures` |

## What the code does, step by step

### The forecasting set-up (used everywhere)

The *feature frame* (`data/processed/features.parquet`) has one row per trading day t holding
everything known at the close of t, plus the target `y = r_{t+1}` (next day's return) and its
date `target_date`. Rows are addressed by position i = 0, ..., N-1.

With a rolling window of W = 2500 days, the **forecast origins** are i = W, ..., N-1
(6,768 forecasts, 1999-12-27 to 2026-11-20). At origin i every model may only use rows
i-W ... i-1 as training pairs, i.e. the returns r_{i-W+1} ... r_i, all known at the close of t.
It then forecasts the tau-quantile q_t of r_{t+1} for tau = 1% and 5%. VaR is -q_t, and a
**violation** (hit) is a day with r_{t+1} < q_t. All forecast files share one long format:
`model, date (= t+1), tau, q, r (= realized r_{t+1})`.

### Step 1: data (`src/data.py`)

1. **Raw data.** `load_raw` reads the newest snapshot `data/raw/GSPC_<date>.csv`. Only if none
   exists does it download daily S&P 500 prices from Yahoo Finance (`yfinance`), dropping a bar
   dated today (it may be an incomplete intraday bar), and save a new snapshot. Results therefore
   never change silently when Yahoo revises data.
2. **Cleaning.** `clean` sorts by date and removes duplicate dates, rows with a missing
   Close/High/Low and rows with High <= Low, counting each (all counts are 0 in the snapshot).
3. **Features.** `build_features` computes, for each day t:
   - `r` = 100 ln(C_t / C_{t-1}), the percent log return;
   - `rv1` = r_t^2, `rv5` and `rv22` = the mean of r^2 over the last 5 and 22 days (realized
     variance proxies);
   - `park` = (100 ln(H_t/L_t))^2 / (4 ln 2), the Parkinson range-based variance;
   - `y` = r_{t+1} and `target_date`.
   All features use data up to t only. Rows with missing values (the 22 warm-up days and the
   last day, which has no target) are dropped, leaving 9,268 rows.
4. **Regimes.** Day t is *stressed* if rv22_t is above the 80th percentile of rv22 over the
   previous W days t-W ... t-1 (day t itself excluded), and *calm* otherwise. The forecast for t+1
   gets the regime of its origin t, so the regime is known in real time and never uses future
   data. It is stored by forecast date in `regimes.parquet` (22.9% of forecast days are stressed).
5. **Table 1** (`descriptive_stats`): N, mean, standard deviation, min, max, skewness and excess
   kurtosis (bias-corrected), the Jarque-Bera normality test, the empirical 1% and 5% quantiles,
   and Ljung-Box tests at lags 10 and 22 on r (autocorrelation) and r^2 (volatility clustering).
   It covers all 9,290 returns. **Figure 1** plots the returns with stressed days shaded and marks
   the start of the out-of-sample period. `data_summary.json` records the snapshot, the cleaning
   counts and the out-of-sample dates.

### Step 2: GARCH models (`src/garch.py`)

Every day, two models are estimated by maximum likelihood (`arch` package) on the W returns of
the window:

- **GARCH(1,1)-t**: r_s = mu + e_s, sigma_s^2 = omega + alpha e_{s-1}^2 + beta sigma_{s-1}^2,
  with Student-t errors (nu degrees of freedom);
- **GJR-GARCH(1,1)-t**: the same plus gamma e_{s-1}^2 1{e_{s-1} < 0}, so negative shocks can
  raise volatility more than positive ones (leverage effect).

From each fit the code takes mu, nu and the one-day-ahead volatility sigma_{t+1} and builds:

- **GARCH-t and GJR-t**: q = mu + sigma_{t+1} sqrt((nu-2)/nu) t_nu^{-1}(tau). The factor
  sqrt((nu-2)/nu) rescales the Student-t to unit variance, because sigma is a standard deviation.
- **GJR-FHS** (filtered historical simulation): q = mu + sigma_{t+1} z_(k), where z are the W
  standardized residuals of the GJR fit and z_(k) is the k-th smallest, k = ceil(tau W) (the
  25th for 1%, the 125th for 5%). This replaces the t-distribution with the empirical
  distribution of past shocks.

**Speed and robustness.** 6,768 days x 2 models = 13,536 estimations. The origins are cut into
28 contiguous blocks that run in parallel. Within a block each fit starts from the previous
day's estimates (warm start), which is fast because parameters barely change from one day to the
next. If a fit fails (exception, no convergence or non-finite parameters), `fit` falls back to
arch's default starting values, and then to the previous day's parameters held fixed (sigma is
still updated with the new day's return). The step prints how many fits used each route; in the
main run every fit converged.

### Step 3: machine-learning models (`src/ml.py`)

Both models learn the conditional quantile of y = r_{t+1} directly from the five features
`r, rv1, rv5, rv22, park`, without any distributional assumption:

- **QRF** (Quantile Regression Forest, `quantile_forest`): a random forest that keeps all
  training targets in its leaves. For a new day it weights those targets by how often they share
  a leaf with the new day, and reads the 1% and 5% quantiles from that weighted distribution. One
  forest serves both taus, so its quantiles cannot cross.
- **LightGBM**: gradient-boosted trees trained with the quantile (pinball) loss, one model per
  tau. The two models are separate, so the 1% forecast can lie above the 5% forecast (a quantile
  crossing). Crossings are counted (77 of 6,768 days) and left uncorrected.

**Tuning** (`tune`) runs once, on the first estimation window only (rows 0 ... W-1), so no
out-of-sample data are used. Each grid configuration in `config.yaml` is scored with 5-fold
expanding-window time-series cross-validation (`TimeSeriesSplit`, always training on the past and
validating on the following block) by the mean pinball loss. QRF chooses one configuration for
both taus (loss averaged over taus); LightGBM is tuned separately per tau. All CV scores are saved
in `tuning_cv_results.csv` and the winners in `hyperparameters.json`.

**Forecasting.** The models are retrained every 22 days at origins p = W, W+22, ... on rows
p-W ... p-1 (the same W-day window as GARCH). Each trained model predicts the next 22 origins
from each day's own features (`forecast_group`). The 308 retraining groups run in parallel. Seeds
are fixed and LightGBM runs in deterministic single-thread mode, so results are reproducible.

### Step 4: evaluation (`src/evaluation.py`, `src/report.py`)

For each tau, the forecasts are arranged as a date x model matrix and evaluated on three samples:
all out-of-sample days, calm days only and stressed days only.

- **Tick (pinball) loss** rho_tau(u) = u (tau - 1{u < 0}), u = r - q: the loss whose expected
  value is minimized by the true quantile, so it ranks quantile forecasts. Lower is better.
- **Hit rate** = share of violations; it should be close to tau.
- **Kupiec test** (unconditional coverage): a likelihood-ratio test of hit rate = tau, chi2(1).
- **Christoffersen tests**: *independence* (whether a violation today makes one tomorrow more
  likely, tested with a first-order Markov chain, chi2(1)) and *conditional coverage* = Kupiec +
  independence, chi2(2).
- **DQ test** (Engle-Manganelli dynamic quantile): regresses Hit_t = 1{violation} - tau on a
  constant, the 4 previous hits and the forecast q_t. A good model leaves nothing predictable,
  chi2(6).
- **Diebold-Mariano test**: is the average loss difference to GARCH-t zero? It uses a
  Newey-West (HAC) variance because loss differences are autocorrelated. A negative statistic
  means a lower loss than GARCH-t.
- **Model Confidence Set** (Hansen, Lunde and Nason, 2011; `arch.bootstrap.MCS`): starting from
  all five models, it eliminates the worst model until the remaining ones cannot be told apart at
  the 10% level (range statistic, stationary block bootstrap with 10,000 replications).

Christoffersen and DQ need consecutive days, so they are reported for the full sample only
(calm and stressed days are not contiguous). Results go to `evaluation_long.csv` (one row per
model x tau x sample), from which `report.py` builds:

- **Table 2**: full-sample backtests (hit rate, Kupiec, Christoffersen, DQ, tick loss, DM);
- **Table 3**: the same by regime, with MCS membership;
- **Table 4**: rank of each model by average tick loss in every tau x sample;
- **Figure 2**: 1% forecasts and realized returns in 2007-2009 and Feb-Jun 2020;
- **Figure 3**: cumulative violations vs the expected tau t line;
- **Figure 4**: 250-day rolling mean of each model's tick-loss difference to GARCH-t.

### Robustness (`run.py robustness`)

Five variants, each a small override file in `configs/`: window W = 1000 and 1500, no Parkinson
feature, and regime percentile 75 and 90. A variant reruns only the steps its file lists and
copies the other forecast files from the main run. For example, the regime variants reuse all
forecasts and only reclassify the days. Every variant is evaluated on the main run's dates so
that tick losses are comparable, and the window variants also on their own, longer period.
Table 5 shows tick loss (hit rate) per variant, model, tau and sample.
