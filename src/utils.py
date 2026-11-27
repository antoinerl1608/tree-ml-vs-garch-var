"""Shared helpers: configuration, output folders, model names, LaTeX table writer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "processed" / "features.parquet"
# Model keys in reporting order -> display labels. The first three are GARCH-type, the last two ML.
MODELS = {"garch_t": "GARCH-t", "gjr_t": "GJR-t", "gjr_fhs": "GJR-FHS", "qrf": "QRF",
          "lgbm": "LightGBM"}


def _merge(base: dict, override: dict) -> None:
    """Merge ``override`` into ``base`` in place, recursing into nested dicts."""
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _merge(base[key], val)
        else:
            base[key] = val


def load_config(overrides: list[str] = ()) -> dict:
    """Read config.yaml, apply override files in order and create this run's output folders.

    The main run writes to outputs/{forecasts,tables,figures}; a robustness variant
    (run_name != main) writes to outputs/robustness/<run_name>/{...}.
    """
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    for path in overrides:
        _merge(cfg, yaml.safe_load((ROOT / path).read_text(encoding="utf-8")) or {})
    base = ROOT / "outputs"
    if cfg["run_name"] != "main":
        base = base / "robustness" / cfg["run_name"]
    cfg["dirs"] = {k: base / k for k in ("forecasts", "tables", "figures")}
    for d in cfg["dirs"].values():
        d.mkdir(parents=True, exist_ok=True)
    return cfg


def with_dates(fc: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Replace origin position ``i`` by the forecast date t+1 and the realized return r_{t+1}."""
    i = fc.pop("i").to_numpy()
    fc = fc.assign(date=feat["target_date"].to_numpy()[i], r=feat["y"].to_numpy()[i])
    return fc[["model", "date", "tau", "q", "r"]].reset_index(drop=True)


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def write_latex(path: Path, panels: dict, caption: str, label: str, notes: str = "",
                corner: str = "Model", small: bool = True) -> None:
    """Write a booktabs table. ``panels`` maps tau (one panel per tau) or None (no panel title)
    to a frame of cells; all frames must have the same columns."""
    first = next(iter(panels.values()))
    n = first.shape[1]
    lines = [r"\begin{table}[htbp]", r"\centering", *[r"\small"] * small,
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * n + "}", r"\toprule",
             " & ".join([corner] + [_tex(str(c)) for c in first.columns]) + r" \\"]
    for k, (tau, frame) in enumerate(panels.items()):
        lines.append(r"\midrule")
        if tau is not None:
            lines.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\textit{{Panel {chr(65 + k)}: "
                         rf"$\tau = {tau * 100:g}\%$}}}} \\")
        for idx, row in frame.iterrows():
            lines.append(" & ".join([_tex(str(idx))] + [_tex(str(v)) for v in row]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines.append(rf"\par\vspace{{2pt}}\footnotesize {notes}")
    lines.append(r"\end{table}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
