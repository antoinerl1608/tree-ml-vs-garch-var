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

## GARCH models
- **Parallel blocks.** Origins are split into contiguous blocks of 250 days (`garch.block_size`)
  run in parallel. Within a block each day warm-starts from the previous day's estimates; the
  first day of a block uses arch's default starting values. Finished blocks are appended to the
  forecast files at once, so the step is resumable at block granularity.
- **Convergence.** A fit counts as failed if it raises or `convergence_flag != 0` or a parameter
  is non-finite. Chain: warm start -> default start -> previous day's parameters held fixed
  (`arch_model.fix`, which still updates sigma with the new data). On the first day of a block
  (no previous parameters) the non-converged estimate would be kept and flagged
  `nonconverged`. Main run: all 2 x 6,768 fits converged (28 cold, 6,740 warm), no fallbacks.
- **Quantile of the standardized t** computed as `sqrt((nu-2)/nu) * t.ppf(tau, nu)`; a unit test
  checks it equals `arch`'s `StudentsT.ppf(tau, nu)`.
- **FHS.** z_s = resid_s / sigma_s from the GJR fit on the W-day window; Q_tau is the
  ceil(tau*W)-th smallest z (the 25th for tau=1%, 125th for tau=5% with W=2500).
- **Parameter file** `outputs/forecasts/garch_params.parquet`: one row per forecast date and model
  with mu, omega, alpha, gamma (NaN for GARCH), beta, nu, sigma_{t+1}, fit status and log.
- **Runtime** of the main GARCH step: 7.1 min on 8 cores.
- **Smoke vs full.** Smoke GARCH forecasts can differ from the full run by optimizer tolerance
  (max 0.0007 pp on the last 300 days) because block boundaries, and hence starting values,
  differ. ML smoke forecasts are bit-identical to the full run.

## Machine-learning models
- **Retrain schedule** is global: retrain origins are W, W+22, W+44, ... (feature-frame
  positions); a model trained at p uses rows p-W..p-1 and serves origins p..p+21 with each day's
  own features. 308 retrains in the main run.
- **Tuning** on the first estimation window only (rows 0..W-1, i.e. the training set of the first
  origin), `TimeSeriesSplit(n_splits=5)` (expanding). QRF: one configuration for both tau,
  selected on the pinball loss averaged over the two levels. LightGBM: one model per tau, so the
  grid search is run separately per tau. Chosen (main run): QRF min_samples_leaf=20,
  max_features=3, 500 trees; LightGBM tau=1%: 4 leaves, min_child_samples=50, lr=0.01, 600 trees;
  tau=5%: 4 leaves, min_child_samples=100, lr=0.05, 100 trees. Full CV results in
  `outputs/tables/tuning_cv_results.csv`. Tuning runtime 2.5 min.
- **QRF** uses `quantile_forest` defaults for prediction (weighted quantiles, linear
  interpolation) and `random_state=42`.
- **LightGBM** uses `deterministic=True`, `force_row_wise=True`, `n_jobs=1` (parallelism comes
  from joblib over retrain groups), `random_state=42`; no early stopping.
- **Quantile crossings** are recorded in `outputs/tables/crossings_<model>.csv` and counted in
  `quantile_crossings.csv`, never corrected. Main run: QRF 0, LightGBM 77 of 6,768 dates
  (a single QRF predicts both quantiles from one weighted distribution, so it cannot cross).
- **Smoke runs** reuse the full run's `hyperparameters.json` if present; otherwise they tune on
  the same first window and store the result in the smoke folder.
- **Runtime** of the main ML step: 12.5 min on 8 cores (incl. tuning).

## Evaluation
- **Common sample.** Only (date, tau) pairs forecast by every model are evaluated (none were
  dropped in the main run: 6,768 dates per tau).
- **Kupiec / Christoffersen.** Likelihoods use 0*log(0)=0 so zero-violation samples are finite.
  LR_cc = LR_uc + LR_ind (LR_uc on all T days, LR_ind on the T-1 transitions), chi2(2).
- **Christoffersen and DQ on regime subsamples: N/A.** Calm and stressed days are not
  contiguous, so "yesterday's hit" inside a subsample is often not the previous trading day and
  the Markov / lagged-hit structure is undefined. They are reported for the full sample only.
  Kupiec, tick loss, DM and MCS do not need contiguity and are reported per regime.
- **DQ test.** Regressors: constant, Hit_{t-1..t-4} (Hit = 1{r<q} - tau) and q_t; the first 4
  forecasts are lost to the lags. DQ = b'X'Xb / (tau(1-tau)), df = rank(X) (= 6 unless the
  regressors are collinear, e.g. a sample with no violations).
- **DM test.** d_t = loss(model) - loss(GARCH-t); Newey-West/Bartlett variance with lag
  floor(4 (T/100)^(2/9)) (= 9 for T=6,768); two-sided normal p-value; negative = lower loss than
  GARCH-t. On regime subsamples the same HAC estimator is applied to the subsample sequence.
- **MCS.** `arch.bootstrap.MCS`, range statistic T_R (`method="R"`), stationary bootstrap with
  average block length 22, 10,000 replications, seed 42, 10% level, computed separately for the
  full sample and within each regime. The block length is capped at the sample size (only binds
  in smoke runs with very few stressed days). Note: the MCS eliminates on *standardized* loss
  differences, so a model whose loss is very close to, and highly correlated with, a better
  model (e.g. GJR-FHS vs GJR-t at tau=1% in stressed periods) can be excluded while models with
  higher but noisier losses (QRF, LightGBM) remain in the set. This is a property of the MCS,
  not an error; the table reports what the procedure returns.
- **Table 4** ranks by average tick loss (1 = lowest, ties share the lower rank).
- **Figure 2** shows the 1% forecasts with daily returns as grey bars; Figure 4 uses a 250-day
  trailing mean of the loss difference (first value after 250 days).
- **Runtime** of the evaluation step: under 1 min.
