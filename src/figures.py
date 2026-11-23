"""Figures in a clean academic style, readable in black and white (saved as PDF and PNG)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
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


def _dates(ax: plt.Axes) -> None:
    """Concise date tick labels (avoids overlapping labels on short spans)."""
    loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))


def _legend(ax: plt.Axes, models: list[str], extra: dict[str, dict] | None = None,
            **kw) -> None:
    handles = [plt.Line2D([], [], color=MODEL_STYLE[m]["color"], ls=MODEL_STYLE[m]["ls"],
                          lw=MODEL_STYLE[m]["lw"] + 0.3) for m in models]
    labels = [MODEL_STYLE[m]["label"] for m in models]
    for lab, style in (extra or {}).items():
        handles.append(plt.Line2D([], [], **style))
        labels.append(lab)
    ax.legend(handles, labels, **kw)


def _line(ax: plt.Axes, x, y, m: str, **kw) -> None:
    s = MODEL_STYLE[m]
    ax.plot(x, y, color=s["color"], ls=s["ls"], lw=s["lw"], **kw)


def figure2_zoom(fc: pd.DataFrame, models: list[str], periods: list[list[str]], tau: float,
                 outdir: str | Path) -> None:
    """Figure 2: realized returns and tau-quantile forecasts of all models, zoomed periods."""
    set_style()
    fig, axes = plt.subplots(len(periods), 1, figsize=(6.5, 2.6 * len(periods)))
    axes = np.atleast_1d(axes)
    d = fc.loc[fc["tau"] == tau]
    for ax, (a, b) in zip(axes, periods, strict=True):
        w = d.loc[(d["date"] >= a) & (d["date"] <= b)]
        if w.empty:
            ax.set_visible(False)
            continue
        r = w.drop_duplicates("date").set_index("date")["r"]
        ax.vlines(r.index, 0, r.to_numpy(), color="0.75", lw=0.6, zorder=1)
        for m in models:
            s = w.loc[w["model"] == m].set_index("date")["q"]
            _line(ax, s.index, s.to_numpy(), m)
        ax.axhline(0, color="0.0", lw=0.4)
        ax.set_ylabel("Return / quantile (%)")
        ax.set_title(f"{pd.Timestamp(a):%b %Y} - {pd.Timestamp(b):%b %Y}", loc="left")
        ax.set_xlim(r.index[0], r.index[-1])
        _dates(ax)
    _legend(axes[0], models, ncol=len(models), loc="lower left", bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    save(fig, outdir, "figure2_zoom_q1")


def figure3_cumviol(fc: pd.DataFrame, models: list[str], tau: float, outdir: str | Path) -> None:
    """Figure 3: cumulative violations per model vs the expected tau * t line."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    d = fc.loc[fc["tau"] == tau]
    dates = None
    for m in models:
        s = d.loc[d["model"] == m].sort_values("date")
        _line(ax, s["date"], np.cumsum(s["r"].to_numpy() < s["q"].to_numpy()), m,
              drawstyle="steps-post")
        dates = s["date"]
    expected = {"color": "0.0", "lw": 2.0, "alpha": 0.25}
    ax.plot(dates, tau * np.arange(1, len(dates) + 1), **expected)
    ax.set_ylabel(rf"Cumulative violations ($\tau$ = {tau:.0%})")
    ax.set_xlim(dates.iloc[0], dates.iloc[-1])
    ax.set_ylim(bottom=0)
    _legend(ax, models, {r"Expected ($\tau \cdot t$)": expected}, loc="upper left")
    save(fig, outdir, "figure3_cumulative_violations")


def figure4_rolling_loss(loss: dict[float, pd.DataFrame], models: list[str], bench: str,
                         window: int, outdir: str | Path) -> None:
    """Figure 4: rolling ``window``-day mean tick-loss difference (model - benchmark)."""
    set_style()
    taus = sorted(loss)
    fig, axes = plt.subplots(len(taus), 1, figsize=(6.5, 2.5 * len(taus)), sharex=True)
    axes = np.atleast_1d(axes)
    others = [m for m in models if m != bench]
    for ax, tau in zip(axes, taus, strict=True):
        L = loss[tau]
        for m in others:
            diff = (L[m] - L[bench]).rolling(window, min_periods=window).mean()
            _line(ax, diff.index, diff.to_numpy(), m)
        ax.axhline(0, color="0.0", lw=0.6)
        ax.set_xlim(L.index[0], L.index[-1])
        ax.set_ylabel("Loss diff. vs " + MODEL_STYLE[bench]["label"])
        ax.set_title(rf"$\tau$ = {tau:.0%} (below 0: model beats {MODEL_STYLE[bench]['label']})",
                     loc="left")
    _legend(axes[0], others, ncol=len(others), loc="lower left", bbox_to_anchor=(0, 1.12))
    fig.tight_layout()
    save(fig, outdir, "figure4_rolling_tick_loss_diff")
