# ML vs conventional models for forecasting downside tail risk (VaR)

Empirical pipeline for the thesis *Machine Learning versus Conventional Models for Forecasting
Downside Tail Risk: Out-of-Sample Evidence across Market Regimes*.

Rolling one-day-ahead 1% and 5% quantile (VaR) forecasts for the S&P 500 from GARCH-t, GJR-t,
GJR-FHS, Quantile Regression Forest and LightGBM, evaluated in full sample and by volatility regime.

## Install

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Reproduce

All parameters live in `config.yaml`. Add `--smoke` to any script for a quick end-to-end check
on the last ~300 out-of-sample days (outputs go to `outputs/smoke/`).

*(commands, runtimes and data snapshot date are filled in as steps are completed)*

## Tests

```bash
pytest
ruff check .
```
