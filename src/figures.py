"""Figures in a clean academic style, readable in black and white (saved as PDF and PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Identity of each model is carried by line style (B/W safe), with grey levels as backup.
MODEL_STYLE: dict[str, dict] = {
    "garch_t": {"color": "0.0", "ls": "-", "lw": 1.0, "label": "GARCH-t"},
    "gjr_t": {"color": "0.35", "ls": "--", "lw": 1.0, "label": "GJR-t"},
    "gjr_fhs": {"color": "0.35", "ls": ":", "lw": 1.3, "label": "GJR-FHS"},
    "qrf": {"color": "0.55", "ls": "-.", "lw": 1.0, "label": "QRF"},
    "lgbm": {"color": "0.55", "ls": (0, (5, 1, 1, 1, 1, 1)), "lw": 1.0, "label": "LightGBM"},
}


def set_style() -> None:
    """Apply a minimal serif style with recessive axes."""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save(fig: plt.Figure, outdir: str | Path, name: str) -> None:
    """Save a figure as PDF and PNG and close it."""
    outdir = Path(outdir)
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png")
    plt.close(fig)


def shade_mask(ax: plt.Axes, dates: pd.DatetimeIndex, mask: np.ndarray, **kw) -> None:
    """Shade contiguous runs of ``mask`` as vertical bands."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    for s, e in zip(starts, ends, strict=True):
        ax.axvspan(dates[s], dates[e], lw=0, **kw)


def figure1_regimes(returns: pd.Series, regimes: pd.DataFrame, oos_start: pd.Timestamp,
                    outdir: str | Path, percentile: float) -> None:
    """Figure 1: daily returns with stressed days shaded (regime defined from OOS-ready dates)."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    stressed = regimes["stressed"].reindex(returns.index, fill_value=False).to_numpy()
    shade_mask(ax, returns.index, stressed, color="0.85", zorder=0)
    ax.plot(returns.index, returns.to_numpy(), color="0.0", lw=0.35, zorder=2)
    ax.axvline(oos_start, color="0.0", ls="--", lw=0.7, zorder=3)
    ax.annotate("start of out-of-sample period", xy=(oos_start, ax.get_ylim()[1] * 0.92),
                xytext=(-4, 0), textcoords="offset points", fontsize=7, va="top", ha="right")
    ax.set_ylabel("Daily log return (%)")
    ax.set_xlim(returns.index[0], returns.index[-1])
    ax.text(0.99, 0.03, f"shaded: stressed (rv22 > {percentile:.0f}th pct. of past W days)",
            transform=ax.transAxes, ha="right", fontsize=7, color="0.3")
    save(fig, outdir, "figure1_regimes")
