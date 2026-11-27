"""Tables 2-4 (CSV + LaTeX) and Figures 1-4 (PDF + PNG, greyscale: readable in black and white)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import MODELS, write_latex  # noqa: E402

SAMPLES = ("full", "calm", "stressed")
# Model identity is carried by line style (black-and-white safe), grey level as backup.
STYLE = {"garch_t": {"color": "0.0", "ls": "-", "lw": 1.0},
         "gjr_t": {"color": "0.35", "ls": "--", "lw": 1.0},
         "gjr_fhs": {"color": "0.35", "ls": ":", "lw": 1.3},
         "qrf": {"color": "0.55", "ls": "-.", "lw": 1.0},
         "lgbm": {"color": "0.55", "ls": (0, (5, 1, 1, 1, 1, 1)), "lw": 1.0}}
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})

# ---------------------------------------------------------------------------------- tables
# column of the evaluation results -> (header, number format)
T2_COLS = {"hit_rate": ("Hit rate (%)", "{:.2f}"), "kupiec_p": ("Kupiec p", "{:.3f}"),
           "ind_p": ("Ind. p", "{:.3f}"), "cc_p": ("CC p", "{:.3f}"), "dq_p": ("DQ p", "{:.3f}"),
           "tick_loss": ("Tick loss", "{:.4f}"), "dm_stat": ("DM stat", "{:.2f}"),
           "dm_p": ("DM p", "{:.3f}")}
T3_COLS = {"hit_rate": ("Hit (%)", "{:.2f}"), "kupiec_p": ("Kupiec p", "{:.3f}"),
           "tick_loss": ("Tick loss", "{:.4f}"), "dm_p": ("DM p", "{:.3f}"),
           "in_mcs": ("MCS", "{}")}
NOTE_T2 = ("Hit rate: share of days with $r_{t+1} < q_t$. Kupiec: unconditional coverage "
           r"($\chi^2_1$); Ind./CC: Christoffersen independence ($\chi^2_1$) and conditional "
           r"coverage ($\chi^2_2$); DQ: Engle-Manganelli dynamic quantile test with 4 hit lags "
           r"and the forecast ($\chi^2_6$). DM: Diebold-Mariano test of tick-loss differences vs "
           "GARCH-t, Newey-West variance; negative = lower loss than GARCH-t.")
NOTE_T3 = ("Regime of the forecast for $t+1$ is the regime at origin $t$. Christoffersen and DQ "
           "tests are not reported for regime subsamples (days not contiguous). MCS: membership "
           r"of the 90\% model confidence set on tick loss, computed within each regime.")


def _cell(v, fmt: str) -> str:
    if isinstance(v, bool | np.bool_):
        return "Yes" if v else "No"
    if v is None or (isinstance(v, float | np.floating) and np.isnan(v)):
        return "N/A"
    return fmt.format(v)


def _panels(long: pd.DataFrame, samples: tuple[str, ...], cols: dict) -> dict[float, pd.DataFrame]:
    """One frame of formatted cells per tau: models in rows, (sample x statistic) in columns."""
    d = long.assign(hit_rate=100 * long["hit_rate"])
    out = {}
    for tau, g in d.groupby("tau"):
        frame = {}
        for s in samples:
            gs = g.loc[g["sample"] == s].set_index("model").reindex(list(MODELS))
            prefix = f"{s.capitalize()}: " if len(samples) > 1 else ""
            frame |= {prefix + h: [_cell(v, f) for v in gs[c]] for c, (h, f) in cols.items()}
        out[tau] = pd.DataFrame(frame, index=list(MODELS.values()))
    return out


def tables_2_to_4(long: pd.DataFrame, tdir: Path) -> None:
    """Table 2: full-sample backtests; Table 3: by regime; Table 4: ranking by tick loss."""
    for name, samples, cols, caption, label, note in (
            ("table2_full_sample", ("full",), T2_COLS, "Full-sample out-of-sample backtests",
             "tab:backtests", NOTE_T2),
            ("table3_regimes", ("calm", "stressed"), T3_COLS, "Backtests by volatility regime",
             "tab:regimes", NOTE_T3)):
        panels = _panels(long, samples, cols)
        pd.concat([p.assign(tau=tau).rename_axis("Model").reset_index()
                   for tau, p in panels.items()]).to_csv(tdir / f"{name}.csv", index=False)
        write_latex(tdir / f"{name}.tex", panels, caption, label, note)
        if name == "table2_full_sample":
            for tau, p in panels.items():
                print(f"\nTable 2, tau={tau}\n{p.to_string()}")

    t4 = {}
    for tau in sorted(long["tau"].unique()):
        for s in SAMPLES:
            loss = long.loc[(long["tau"] == tau) & (long["sample"] == s)].set_index("model")[
                "tick_loss"].reindex(list(MODELS))
            rank = loss.rank(method="min").astype(int)  # 1 = lowest loss, ties share a rank
            t4[f"tau={tau:.0%} {s}"] = [f"{rank[m]} ({loss[m]:.4f})" for m in MODELS]
    t4 = pd.DataFrame(t4, index=list(MODELS.values()))
    t4.rename_axis("Model").to_csv(tdir / "table4_ranking.csv")
    write_latex(tdir / "table4_ranking.tex", {None: t4},
                "Model ranking by average tick loss (rank, loss in parentheses)", "tab:ranking",
                "Rank 1 = lowest average tick loss in that sample.")
    print(f"\nTable 4\n{t4.to_string()}")


# --------------------------------------------------------------------------------- figures
def _save(fig: plt.Figure, outdir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(Path(outdir) / f"{name}.{ext}")
    plt.close(fig)


def _line(ax: plt.Axes, x, y, m: str, **kw) -> None:
    ax.plot(x, y, **STYLE[m], **kw)


def _legend(ax: plt.Axes, models: list[str], extra: dict | None = None, **kw) -> None:
    handles = [plt.Line2D([], [], **{**STYLE[m], "lw": STYLE[m]["lw"] + 0.3}) for m in models]
    labels = [MODELS[m] for m in models]
    for lab, style in (extra or {}).items():
        handles.append(plt.Line2D([], [], **style))
        labels.append(lab)
    ax.legend(handles, labels, **kw)


def figure1_regimes(returns: pd.Series, stressed: pd.Series, oos_start: pd.Timestamp,
                    outdir: Path, percentile: float) -> None:
    """Figure 1: daily returns, stressed origin days shaded, start of the out-of-sample period."""
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    mask = stressed.reindex(returns.index, fill_value=False).to_numpy().astype(int)
    edges = np.diff(np.concatenate([[0], mask, [0]]))  # +1 starts / -1 ends of stressed runs
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1, strict=True):
        ax.axvspan(returns.index[s], returns.index[e], lw=0, color="0.85", zorder=0)
    ax.plot(returns.index, returns.to_numpy(), color="0.0", lw=0.35, zorder=2)
    ax.axvline(oos_start, color="0.0", ls="--", lw=0.7, zorder=3)
    ax.annotate("start of out-of-sample period", xy=(oos_start, ax.get_ylim()[1] * 0.92),
                xytext=(-4, 0), textcoords="offset points", fontsize=7, va="top", ha="right")
    ax.set_ylabel("Daily log return (%)")
    ax.set_xlim(returns.index[0], returns.index[-1])
    ax.text(0.99, 0.03, f"shaded: stressed (rv22 > {percentile:.0f}th pct. of past W days)",
            transform=ax.transAxes, ha="right", fontsize=7, color="0.3")
    _save(fig, outdir, "figure1_regimes")


def figures_2_to_4(fc: pd.DataFrame, losses: dict[float, pd.DataFrame], cfg: dict) -> None:
    """Figure 2: 1% forecasts in zoom periods; 3: cumulative violations; 4: rolling loss diff."""
    models, outdir, tau = list(MODELS), cfg["dirs"]["figures"], min(cfg["design"]["taus"])
    d = fc.loc[fc["tau"] == tau]

    periods = cfg["evaluation"]["zoom_periods"]
    fig, axes = plt.subplots(len(periods), 1, figsize=(6.5, 2.6 * len(periods)))
    for ax, (a, b) in zip(np.atleast_1d(axes), periods, strict=True):
        w = d.loc[(d["date"] >= a) & (d["date"] <= b)]
        r = w.drop_duplicates("date").set_index("date")["r"]
        ax.vlines(r.index, 0, r.to_numpy(), color="0.75", lw=0.6, zorder=1)  # returns as bars
        for m in models:
            s = w.loc[w["model"] == m].set_index("date")["q"]
            _line(ax, s.index, s.to_numpy(), m)
        ax.axhline(0, color="0.0", lw=0.4)
        ax.set_ylabel("Return / quantile (%)")
        ax.set_title(f"{pd.Timestamp(a):%b %Y} - {pd.Timestamp(b):%b %Y}", loc="left")
        ax.set_xlim(r.index[0], r.index[-1])
        loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
    _legend(np.atleast_1d(axes)[0], models, ncol=len(models), loc="lower left",
            bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    _save(fig, outdir, "figure2_zoom_q1")

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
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
    _save(fig, outdir, "figure3_cumulative_violations")

    bench, window = cfg["garch"]["benchmark"], cfg["evaluation"]["rolling_window"]
    others = [m for m in models if m != bench]
    taus = sorted(losses)
    fig, axes = plt.subplots(len(taus), 1, figsize=(6.5, 2.5 * len(taus)), sharex=True)
    for ax, t in zip(np.atleast_1d(axes), taus, strict=True):
        L = losses[t]
        for m in others:
            _line(ax, L.index, (L[m] - L[bench]).rolling(window).mean().to_numpy(), m)
        ax.axhline(0, color="0.0", lw=0.6)
        ax.set_xlim(L.index[0], L.index[-1])
        ax.set_ylabel("Loss diff. vs " + MODELS[bench])
        ax.set_title(rf"$\tau$ = {t:.0%} (below 0: model beats {MODELS[bench]})", loc="left")
    _legend(np.atleast_1d(axes)[0], others, ncol=len(others), loc="lower left",
            bbox_to_anchor=(0, 1.12))
    fig.tight_layout()
    _save(fig, outdir, "figure4_rolling_tick_loss_diff")
