"""Shared helpers: configuration, CLI, logging, seeding, paths and resumable parquet I/O."""

from __future__ import annotations

import argparse
import copy
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: str | Path = "config.yaml", overrides: list[str | Path] | None = None,
                smoke: bool = False) -> dict[str, Any]:
    """Load the base config, apply override files in order, and resolve output paths.

    Output directories are redirected when ``smoke`` is set (``paths.smoke_root``) or when
    ``run_name`` differs from ``main`` (``outputs/robustness/<run_name>``). Inputs (data) are
    never redirected.
    """
    with open(ROOT / path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for ov in overrides or []:
        with open(ROOT / ov, encoding="utf-8") as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
    cfg["smoke"] = smoke
    cfg["paths"] = resolve_output_paths(cfg)
    return cfg


def resolve_output_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute absolute output directories for this run (main / robustness / smoke)."""
    paths = dict(cfg["paths"])
    base = ROOT / "outputs"
    if cfg.get("run_name", "main") != "main":
        base = base / "robustness" / cfg["run_name"]
    if cfg.get("smoke"):
        base = ROOT / paths["smoke_root"] / cfg.get("run_name", "main")
    for key in ("forecasts", "tables", "figures"):
        if base == ROOT / "outputs":
            paths[key] = ROOT / paths[key]
        else:
            paths[key] = base / key
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    paths["base"] = base
    return paths


def base_parser(description: str) -> argparse.ArgumentParser:
    """CLI parser shared by all scripts (``--smoke``, ``--config``, ``--override``)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--smoke", action="store_true", help="run only the last ~300 OOS days")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--override", action="append", default=[],
                   help="YAML file(s) whose keys override config.yaml")
    return p


def setup_logging(name: str, cfg: dict[str, Any] | None = None) -> logging.Logger:
    """Log to console and to ``<outputs base>/<name>.log``."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if cfg is not None:
        fh = logging.FileHandler(Path(cfg["paths"]["base"]) / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    """Seed Python and NumPy global RNGs."""
    random.seed(seed)
    np.random.seed(seed)


def read_parquet_or_empty(path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Read a parquet file, or return an empty frame with ``columns`` if it does not exist."""
    path = Path(path)
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=columns)


def append_parquet(path: str | Path, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Append rows to a parquet file, dropping duplicates on ``keys`` (keeps the new rows)."""
    path = Path(path)
    old = read_parquet_or_empty(path, list(new.columns))
    frames = [f for f in (old, new) if len(f)]
    out = pd.concat(frames, ignore_index=True) if frames else new
    out = out.drop_duplicates(subset=keys, keep="last").sort_values(keys).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def to_latex(df: pd.DataFrame, path: str | Path, caption: str, label: str,
             float_format: str = "%.3f") -> None:
    """Write a booktabs LaTeX table (no jinja dependency)."""
    cols = list(df.columns)
    lines = [
        r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
        " & ".join([_tex(df.index.name or "")] + [_tex(str(c)) for c in cols]) + r" \\",
        r"\midrule",
    ]
    for idx, row in df.iterrows():
        cells = [_fmt(v, float_format) for v in row]
        lines.append(" & ".join([_tex(str(idx))] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(v: Any, float_format: str) -> str:
    if isinstance(v, float | np.floating):
        return "--" if np.isnan(v) else float_format % v
    if isinstance(v, int | np.integer):
        return str(int(v))
    return _tex(str(v))


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


MODEL_LABELS: dict[str, str] = {"garch_t": "GARCH-t", "gjr_t": "GJR-t", "gjr_fhs": "GJR-FHS",
                                "qrf": "QRF", "lgbm": "LightGBM"}
