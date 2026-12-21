"""Figures drawn only from saved result files (results/), never from re-fitted models.

Every figure is labelled as a simulated backtest. SVG output is deterministic (fixed hash salt, no date).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import ResearchConfig

plt.rcParams.update(
    {
        "svg.hashsalt": "signallab",
        "svg.fonttype": "path",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#c9c9c9",
        "axes.labelcolor": "#191919",
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.grid": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "axes.axisbelow": True,
    }
)
TEXT, TEXT2 = "#191919", "#666666"
# Fixed categorical order (validated palette, light surface); benchmarks use neutral inks, not hues.
COLORS = {
    "xgboost": "#257de0",
    "ridge": "#f47230",
    "momentum_12_1": "#00b894",
    "low_vol": "#f2a600",
    "equal_weight": "#666666",
    "spy_buy_hold": "#191919",
}
LABELS = {
    "xgboost": "XGBoost",
    "ridge": "Ridge",
    "momentum_12_1": "12-1 momentum",
    "low_vol": "Low volatility",
    "equal_weight": "Equal weight (9 ETFs)",
    "spy_buy_hold": "SPY buy & hold",
}
SIM = "Simulated backtest, not live trading."
METADATA = {"Date": None, "Creator": "signallab"}


def _save(fig: plt.Figure, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.svg"
    fig.savefig(p, format="svg", bbox_inches="tight", metadata=METADATA)
    fig.savefig(out / f"{name}.png", format="png", dpi=160, bbox_inches="tight")  # local preview, git-ignored
    plt.close(fig)
    return p


def _daily(results: Path, variant: str, strat: str) -> pd.DataFrame:
    d = pd.read_csv(results / "backtests" / variant / f"{strat}_daily.csv", parse_dates=["date"])
    return d.set_index("date")


def _summary(results: Path, variant: str) -> dict[str, Any]:
    return dict(json.loads((results / "backtests" / variant / "summary.json").read_text(encoding="utf-8")))


def _end_labels(ax: plt.Axes, series: dict[str, pd.Series], fmt: str = "{:.2f}", log: bool = False) -> None:
    """Direct labels at line ends, nudged apart so they never collide."""
    ends = sorted(((float(s.iloc[-1]), k) for k, s in series.items()), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    span = (np.log(hi) - np.log(lo)) if log else (hi - lo)
    min_gap = 0.045 * span
    placed: list[float] = []
    x = max(s.index[-1] for s in series.values())
    for v, k in ends:
        y = np.log(v) if log else v
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        yy = float(np.exp(y)) if log else y
        ax.annotate(
            f"{LABELS[k]}  {fmt.format(v)}",
            xy=(x, yy),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
            annotation_clip=False,
        )
        ax.plot([x], [v], marker="o", ms=4, color=COLORS[k], zorder=5, clip_on=False)


def fig_model_comparison(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    sm = json.loads((results / "evaluation" / "signal_metrics.json").read_text(encoding="utf-8"))["primary"]
    summ = _summary(results, "primary")["strategies"]
    models = ["xgboost", "ridge", "momentum_12_1", "low_vol"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    for i, m in enumerate(models):
        bs = sm[m]["mean_ic_bootstrap"]
        a.plot([bs["ci_low"], bs["ci_high"]], [i, i], color=COLORS[m], lw=2, solid_capstyle="round")
        a.plot([bs["estimate"]], [i], "o", ms=8, color=COLORS[m], mec="white", mew=2)
        a.annotate(
            f"{bs['estimate']:+.3f}",
            (bs["ci_high"], i),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    a.axvline(0, color=TEXT2, lw=1)
    a.set_yticks(range(len(models)), [LABELS[m] for m in models])
    a.invert_yaxis()
    a.set_xlabel("Mean monthly Spearman IC, 95% block-bootstrap CI")
    a.set_title("Signal quality, 95 test months (2019–2026)")
    a.grid(axis="y", visible=False)
    order = ["xgboost", "ridge", "momentum_12_1", "low_vol", "equal_weight", "spy_buy_hold"]
    vals = [100 * summ[m]["ann_return_net"] for m in order]
    gross = [100 * summ[m]["ann_return_gross"] for m in order]
    y = np.arange(len(order))
    b.barh(y, vals, height=0.55, color=[COLORS[m] for m in order], edgecolor="white", linewidth=2)
    for yi, v, g in zip(y, vals, gross, strict=True):
        b.annotate(
            f"{v:.1f}%  (gross {g:.1f}%)",
            (v, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    b.set_yticks(y, [LABELS[m] for m in order])
    b.invert_yaxis()
    b.set_xlim(0, max(vals) * 1.55)
    b.set_xlabel("Annualised return, net of 5 bps one-way costs (%)")
    b.set_title("Top-3 portfolios vs benchmarks")
    b.grid(axis="y", visible=False)
    fig.text(
        0,
        -0.04,
        f"{SIM} Signal at the month-end close, trade at the next open. Source: results/evaluation, "
        "results/backtests/primary.",
        fontsize=7.5,
        color=TEXT2,
    )
    fig.tight_layout()
    return _save(fig, out, "fig1_model_comparison")


def fig_cumulative(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    strats = ["xgboost", "ridge", "momentum_12_1", "equal_weight", "spy_buy_hold"]
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    series = {}
    for s in strats:
        e = _daily(results, "primary", s)["equity"]
        series[s] = e
        ax.plot(
            e.index,
            e,
            color=COLORS[s],
            lw=2 if s in ("xgboost", "ridge", "momentum_12_1") else 1.5,
            ls="--" if s == "spy_buy_hold" else "-",
            label=LABELS[s],
        )
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1, 1.5, 2, 2.5, 3, 3.5], ["0.8", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5"])
    ax.minorticks_off()
    ax.set_ylabel("Growth of 1 (log scale, net)")
    ax.set_title("Cumulative net equity, test period 2019-01-02 to 2026-12-01")
    _end_labels(ax, series, log=True)
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    fig.text(
        0,
        -0.03,
        f"{SIM} Top-3 long-only, monthly, 5 bps one-way. Source: results/backtests/primary/*_daily.csv.",
        fontsize=7.5,
        color=TEXT2,
    )
    return _save(fig, out, "fig2_cumulative_returns")


def fig_drawdown(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    strats = ["xgboost", "ridge", "momentum_12_1", "equal_weight"]
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    for s in strats:
        e = _daily(results, "primary", s)["equity"]
        dd = 100 * (e / np.maximum.accumulate(np.maximum(e, 1.0)) - 1)
        ax.plot(dd.index, dd, color=COLORS[s], lw=1.2, label=LABELS[s])
    ax.set_ylabel("Drawdown from peak (%)")
    ax.set_title("Drawdowns, test period")
    ax.legend(loc="lower right", fontsize=8, ncol=4)
    fig.text(0, -0.04, f"{SIM} Source: results/backtests/primary/*_daily.csv.", fontsize=7.5, color=TEXT2)
    return _save(fig, out, "fig3_drawdowns")


def fig_rolling_ic(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    series = {}
    for m in ["xgboost", "ridge", "momentum_12_1"]:
        p = pd.read_csv(results / "evaluation" / "per_date" / "primary" / f"{m}.csv", parse_dates=["date"])
        r = p.set_index("date")["ic"].rolling(12, min_periods=12).mean().dropna()
        series[m] = r
        ax.plot(r.index, r, color=COLORS[m], label=LABELS[m])
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_ylabel("12-month rolling mean IC")
    ax.set_title("Rolling information coefficient (Spearman, 9 ETFs per month)")
    _end_labels(ax, series, fmt="{:+.2f}")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    fig.text(
        0,
        -0.04,
        "Each point averages 12 monthly ICs; with 9 assets a single month's IC has SD ≈ 0.4. "
        "Source: results/evaluation/per_date/primary.",
        fontsize=7.5,
        color=TEXT2,
    )
    return _save(fig, out, "fig4_rolling_ic")


def fig_costs(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    bps = [0.0, 5.0, 10.0, 25.0]
    variants = {0.0: "cost_0bps", 5.0: "primary", 10.0: "cost_10bps", 25.0: "cost_25bps"}
    strats = ["xgboost", "ridge", "momentum_12_1", "equal_weight"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    series = {}
    for s in strats:
        v = [100 * _summary(results, variants[c])["strategies"][s]["ann_return_net"] for c in bps]
        series[s] = pd.Series(v, index=bps)
        a.plot(bps, v, marker="o", ms=5, color=COLORS[s], label=LABELS[s], mec="white", mew=1.5)
    a.set_xticks(bps)
    a.set_xlabel("One-way cost (bps); 5 = pre-registered")
    a.set_ylabel("Annualised net return (%)")
    a.set_title("Cost sensitivity")
    a.set_xlim(-1, 26)
    _end_labels(a, series, fmt="{:.1f}%")
    summ = _summary(results, "primary")["strategies"]
    t = [summ[s]["one_way_turnover_per_year"] for s in strats]
    y = np.arange(len(strats))
    b.barh(y, t, height=0.55, color=[COLORS[s] for s in strats], edgecolor="white", linewidth=2)
    for yi, v, s in zip(y, t, strats, strict=True):
        b.annotate(
            f"{v:.1f}×   drag {100 * summ[s]['cost_drag_ann']:.2f}%/yr",
            (v, yi),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    b.set_yticks(y, [LABELS[s] for s in strats])
    b.invert_yaxis()
    b.set_xlim(0, max(t) * 1.9)
    b.set_xlabel("One-way turnover per year (× equity)")
    b.set_title("Turnover and cost drag at 5 bps")
    b.grid(axis="y", visible=False)
    fig.text(0, -0.04, f"{SIM} Source: results/backtests/{{primary,cost_*}}/summary.json.", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    return _save(fig, out, "fig5_costs")


def fig_importance(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    imp = pd.read_csv(results / "test" / "primary" / "importance_xgboost.csv").set_index("fold")
    share = imp.div(imp.sum(axis=1), axis=0)
    mean = share.mean().sort_values()
    lo, hi = share.min()[mean.index], share.max()[mean.index]
    coef = pd.read_csv(results / "test" / "primary" / "importance_ridge.csv").set_index("fold")
    cm = coef.mean()[mean.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    y = np.arange(len(mean))
    a.barh(y, 100 * mean, height=0.6, color=COLORS["xgboost"], edgecolor="white", linewidth=1.5)
    a.hlines(y, 100 * lo, 100 * hi, color=TEXT, lw=1)
    a.set_yticks(y, mean.index)
    a.set_xlabel("Share of total gain (%), mean and range over 8 folds")
    a.set_title("XGBoost: in-sample split gain")
    a.grid(axis="y", visible=False)
    b.barh(y, 1e4 * cm, height=0.6, color=COLORS["ridge"], edgecolor="white", linewidth=1.5)
    b.axvline(0, color=TEXT2, lw=1)
    b.set_xlabel("Standardised coefficient (bp of monthly return per SD), mean of 8 folds")
    alpha = json.loads((results / "test" / "primary" / "experiment.json").read_text(encoding="utf-8"))["selection"]
    b.set_title(f"Ridge (validation-selected α = {alpha['ridge']['alpha']:g})")
    b.grid(axis="y", visible=False)
    fig.text(
        0,
        -0.03,
        "Caveat: importances describe the fitted training-fold models, not out-of-sample value; the "
        "test ICs of both models are indistinguishable from zero, so neither panel identifies a useful predictor.",
        fontsize=7.5,
        color=TEXT2,
    )
    fig.tight_layout()
    return _save(fig, out, "fig6_feature_importance")


def fig_robustness(cfg: ResearchConfig, results: Path, out: Path) -> Path:
    rows = [
        ("primary", "Primary (monthly, 5 bps)"),
        ("cost_10bps", "10 bps"),
        ("cost_25bps", "25 bps"),
        ("quarterly_rebalance", "Quarterly rebalance"),
        ("top_2", "Top-2"),
        ("top_4", "Top-4"),
        ("next_close_execution", "Next-close execution"),
        ("rolling_5y", "Rolling 5-y window"),
        ("horizon_5", "h = 5, weekly"),
        ("horizon_63", "h = 63, quarterly"),
    ]
    models = ["xgboost", "ridge", "momentum_12_1"]
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    off = {"xgboost": -0.22, "ridge": 0.0, "momentum_12_1": 0.22}
    for i, (v, _) in enumerate(rows):
        st = _summary(results, v)["strategies"]
        for m in models:
            if m in st:
                ax.plot(
                    100 * st[m]["active_ann_return_geometric"],
                    i + off[m],
                    "o",
                    ms=7,
                    color=COLORS[m],
                    mec="white",
                    mew=1.5,
                    label=LABELS[m] if i == 0 else None,
                )
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Annualised net return minus equal-weight benchmark (percentage points)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8)
    ax.set_title("Robustness checks (all predeclared, exploratory; point estimates only)", pad=24)
    fig.text(
        0,
        -0.04,
        f"{SIM} Rolling-window run has no baseline (baselines do not train). Source: results/backtests/*/summary.json.",
        fontsize=7.5,
        color=TEXT2,
    )
    return _save(fig, out, "fig7_robustness")


def make_all_figures(cfg: ResearchConfig, results: Path, out: Path) -> list[Path]:
    return [
        f(cfg, results, out)
        for f in (
            fig_model_comparison,
            fig_cumulative,
            fig_drawdown,
            fig_rolling_ic,
            fig_costs,
            fig_importance,
            fig_robustness,
        )
    ]
