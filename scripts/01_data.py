"""Step 1: load/download S&P 500 data, clean it, build features and Table 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import clean_prices, descriptive_stats, load_or_download, log_returns  # noqa: E402
from src.features import build_features, origin_positions  # noqa: E402
from src.figures import figure1_regimes  # noqa: E402
from src.regimes import classify_regimes, regime_for_forecasts  # noqa: E402
from src.utils import ROOT, base_parser, load_config, setup_logging, to_latex  # noqa: E402


def main() -> None:
    """Run the data step."""
    parser = base_parser(__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download a new snapshot")
    args = parser.parse_args()
    cfg = load_config(args.config, args.override, smoke=args.smoke)
    log = setup_logging("01_data", cfg)

    raw, snap = load_or_download(cfg, args.refresh, log)
    prices, report = clean_prices(raw, log)
    proc = ROOT / cfg["data"]["processed_dir"]
    proc.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(proc / "prices.parquet")

    d = cfg["design"]
    feat = build_features(prices, d["rv_short"], d["rv_long"])
    feat.to_parquet(proc / "features.parquet")
    log.info("features: %d rows, %s to %s", len(feat), feat.index[0].date(),
             feat.index[-1].date())

    pos = origin_positions(len(feat), d["window"])
    first = feat.iloc[pos[0]]
    log.info("OOS (W=%d): first origin %s, first forecast date %s, last forecast date %s, "
             "%d forecasts", d["window"], feat.index[pos[0]].date(),
             first["target_date"].date(), feat["target_date"].iloc[-1].date(), len(pos))

    # Regimes (depend on W and the percentile -> stored with this run's forecasts)
    pct = cfg["regimes"]["percentile"]
    regimes = classify_regimes(feat, d["window"], pct)
    regimes.to_parquet(cfg["paths"]["forecasts"] / "regimes_origin.parquet")
    by_fc = regime_for_forecasts(regimes)
    by_fc.to_parquet(cfg["paths"]["forecasts"] / "regimes.parquet", index=False)
    share = (by_fc["regime"] == "stressed").mean()
    log.info("regimes (pct=%s): %d OOS days, stressed share %.1f%%", pct, len(by_fc),
             100 * share)
    returns = log_returns(prices["Close"]).dropna()
    figure1_regimes(returns, regimes, first["target_date"], cfg["paths"]["figures"], pct)

    table1 = descriptive_stats(returns)
    tdir = cfg["paths"]["tables"]
    table1.to_csv(tdir / "table1_descriptives.csv")
    to_latex(table1, tdir / "table1_descriptives.tex",
             "Descriptive statistics of daily S\\&P 500 log returns (\\%)", "tab:descriptives",
             "%.4f")
    meta = {"snapshot": snap, "cleaning": report, "n_features": len(feat),
            "oos_first_forecast_date": str(first["target_date"].date()),
            "oos_n_forecasts": int(len(pos)), "stressed_share_oos": float(share)}
    (tdir / "data_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(table1.round(4).to_string())


if __name__ == "__main__":
    main()
