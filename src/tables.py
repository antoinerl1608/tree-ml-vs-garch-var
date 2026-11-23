"""Build and write Tables 2-4 (CSV + LaTeX) from the long evaluation results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import MODEL_LABELS, _tex

# column -> (header, format)
T2_COLS = {"hit_rate": ("Hit rate (%)", "{:.2f}"), "kupiec_p": ("Kupiec p", "{:.3f}"),
           "ind_p": ("Ind. p", "{:.3f}"), "cc_p": ("CC p", "{:.3f}"), "dq_p": ("DQ p", "{:.3f}"),
           "tick_loss": ("Tick loss", "{:.4f}"), "dm_stat": ("DM stat", "{:.2f}"),
           "dm_p": ("DM p", "{:.3f}")}
T3_COLS = {"hit_rate": ("Hit (%)", "{:.2f}"), "kupiec_p": ("Kupiec p", "{:.3f}"),
           "tick_loss": ("Tick loss", "{:.4f}"), "dm_p": ("DM p", "{:.3f}"),
           "in_mcs": ("MCS", "{}")}


def _fmt_cell(v: object, fmt: str) -> str:
    if isinstance(v, bool | np.bool_):
        return "Yes" if v else "No"
    if v is None or (isinstance(v, float | np.floating) and np.isnan(v)):
        return "N/A"
    return fmt.format(v)


def _prep(long: pd.DataFrame) -> pd.DataFrame:
    d = long.copy()
    d["hit_rate"] = 100 * d["hit_rate"]
    return d


def table2(long: pd.DataFrame, models: list[str]) -> dict[float, pd.DataFrame]:
    """Full-sample backtests: one panel per tau, models in rows (formatted strings)."""
    d = _prep(long.loc[long["sample"] == "full"])
    out = {}
    for tau, g in d.groupby("tau"):
        g = g.set_index("model").reindex(models)
        panel = pd.DataFrame({h: [_fmt_cell(v, f) for v in g[c]] for c, (h, f) in T2_COLS.items()},
                             index=[MODEL_LABELS[m] for m in models])
        out[tau] = panel
    return out


def table3(long: pd.DataFrame, models: list[str]) -> dict[float, pd.DataFrame]:
    """Calm vs stressed: hit rate, Kupiec p, tick loss, DM p, MCS membership per tau."""
    d = _prep(long.loc[long["sample"].isin(["calm", "stressed"])])
    out = {}
    for tau, g in d.groupby("tau"):
        cols = {}
        for reg in ("calm", "stressed"):
            gg = g.loc[g["sample"] == reg].set_index("model").reindex(models)
            for c, (h, f) in T3_COLS.items():
                cols[f"{reg.capitalize()}: {h}"] = [_fmt_cell(v, f) for v in gg[c]]
        out[tau] = pd.DataFrame(cols, index=[MODEL_LABELS[m] for m in models])
    return out


def table4(long: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Rank of each model by average tick loss (1 = lowest) per tau and sample."""
    cols = {}
    for tau in sorted(long["tau"].unique()):
        for s in ("full", "calm", "stressed"):
            g = long.loc[(long["tau"] == tau) & (long["sample"] == s)].set_index("model")
            loss = g["tick_loss"].reindex(models)
            rank = loss.rank(method="min").astype(int)
            cols[f"tau={tau:.0%} {s}"] = [f"{rank[m]} ({loss[m]:.4f})" for m in models]
    return pd.DataFrame(cols, index=[MODEL_LABELS[m] for m in models])


def panels_to_csv(panels: dict[float, pd.DataFrame], path: Path) -> None:
    """Stack panels into one CSV with a tau column."""
    frames = [p.assign(tau=tau).rename_axis("Model").reset_index() for tau, p in panels.items()]
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def panels_to_latex(panels: dict[float, pd.DataFrame], path: Path, caption: str,
                    label: str, notes: str = "") -> None:
    """One booktabs table with a panel per tau (cells are pre-formatted strings)."""
    first = next(iter(panels.values()))
    ncol = first.shape[1]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\begin{tabular}{l" + "r" * ncol + "}", r"\toprule",
             " & ".join(["Model"] + [_tex(c) for c in first.columns]) + r" \\"]
    for k, (tau, p) in enumerate(panels.items()):
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{ncol + 1}}}{{l}}{{\textit{{Panel {chr(65 + k)}: "
                     rf"$\tau = {tau * 100:g}\%$}}}} \\")
        for idx, row in p.iterrows():
            lines.append(" & ".join([_tex(str(idx))] + [_tex(str(v)) for v in row]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines.append(rf"\par\vspace{{2pt}}\footnotesize {notes}")
    lines.append(r"\end{table}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def frame_to_latex(df: pd.DataFrame, path: Path, caption: str, label: str,
                   notes: str = "") -> None:
    """Single-panel table of pre-formatted strings."""
    panels_to_latex({0.0: df}, path, caption, label, notes)
    text = Path(path).read_text(encoding="utf-8")
    text = "\n".join(ln for ln in text.splitlines() if "Panel A" not in ln)
    Path(path).write_text(text + "\n", encoding="utf-8")
