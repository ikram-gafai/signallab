"""Signal-quality and portfolio-performance metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation with average ranks for ties; NaN if either side is constant."""
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def per_date_signal(pred: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """One row per signal date: IC, top-k vs bottom-k spread, hit rates. Rows without labels are skipped."""
    out = []
    for d, g in pred.dropna(subset=["fwd_ret"]).groupby("date", sort=True):
        s, y = g["score"].to_numpy(), g["fwd_ret_demeaned"].to_numpy()
        ic = spearman(s, y)
        order = np.lexsort((g["ticker"].to_numpy(), -s))  # score desc, ticker asc (portfolio tie rule)
        top, bot = order[:k], order[-k:]
        informative = np.ptp(s) > 0
        med = np.median(y)
        pred_above = s > np.median(s)
        direc = float(np.mean(y[pred_above] > med)) if informative and pred_above.any() else float("nan")
        out.append(
            {
                "date": pd.Timestamp(d),
                "fold": int(g["fold"].iloc[0]) if "fold" in g else pd.Timestamp(d).year,
                "ic": ic,
                "top_minus_bottom": float(y[top].mean() - y[bot].mean()) if informative else float("nan"),
                "top_k_mean_demeaned": float(y[top].mean()) if informative else float("nan"),
                "top_hit_rate": float(np.mean(y[top] > med)) if informative else float("nan"),
                "directional_accuracy": direc,
                # Errors use the per-date demeaned prediction: the label is a relative (demeaned) return.
                "mae": float(np.mean(np.abs(s - s.mean() - y))),
                "rmse": float(np.sqrt(np.mean((s - s.mean() - y) ** 2))),
                "mae_zero": float(np.mean(np.abs(y))),
                "rmse_zero": float(np.sqrt(np.mean(y**2))),
            }
        )
    return pd.DataFrame(out)


def summarise_signal(per_date: pd.DataFrame, regression: bool) -> dict[str, Any]:
    ic = per_date["ic"].dropna()
    n = len(ic)
    res: dict[str, Any] = {"n_dates": len(per_date), "n_ic": n}
    if n:
        sd = float(ic.std(ddof=1)) if n > 1 else float("nan")
        res.update(
            {
                "mean_ic": float(ic.mean()),
                "sd_ic": sd,
                "icir_monthly": float(ic.mean() / sd) if sd else float("nan"),
                "t_stat_naive": float(ic.mean() / sd * np.sqrt(n)) if sd else float("nan"),
                "share_positive_ic": float((ic > 0).mean()),
                "mean_top_minus_bottom": float(per_date["top_minus_bottom"].mean()),
                "top_hit_rate": float(per_date["top_hit_rate"].mean()),
                "directional_accuracy": float(per_date["directional_accuracy"].mean()),
            }
        )
    else:
        res.update({"mean_ic": None, "note": "constant score: IC undefined"})
    if regression:
        res.update(
            {
                "mae": float(per_date["mae"].mean()),
                "rmse": float(np.sqrt((per_date["rmse"] ** 2).mean())),
                "mae_zero_forecast": float(per_date["mae_zero"].mean()),
                "rmse_zero_forecast": float(np.sqrt((per_date["rmse_zero"] ** 2).mean())),
            }
        )
    return res


def ic_by_year(per_date: pd.DataFrame) -> pd.DataFrame:
    """Mean IC per execution year (= walk-forward fold), not per signal year."""
    g = per_date.groupby("fold")["ic"]
    return pd.DataFrame({"mean_ic": g.mean(), "n": g.count()})


def max_drawdown(equity: pd.Series) -> float:
    e = np.r_[1.0, equity.to_numpy()]
    peak = np.maximum.accumulate(e)
    return float((e / peak - 1).min())


def performance(daily: pd.DataFrame, bench: pd.Series | None = None, sessions_per_year: int = 252) -> dict[str, Any]:
    """Annualised stats from daily net returns. The first row is the entry session (return 0, entry cost)."""
    net = daily["net_ret"]
    gross = daily["gross_ret"]
    n = len(net) - 1  # number of return intervals
    years = n / sessions_per_year
    eq_net = float(np.prod(1 + net.to_numpy()))
    eq_gross = float(np.prod(1 + gross.to_numpy()))
    r = net.iloc[1:]
    sd = float(r.std(ddof=1))
    res: dict[str, Any] = {
        "start": daily.index[0].strftime("%Y-%m-%d"),
        "end": daily.index[-1].strftime("%Y-%m-%d"),
        "sessions": int(n),
        "years": years,
        "total_return_net": eq_net - 1,
        "total_return_gross": eq_gross - 1,
        "ann_return_net": eq_net ** (1 / years) - 1,
        "ann_return_gross": eq_gross ** (1 / years) - 1,
        "ann_vol": sd * np.sqrt(sessions_per_year),
        "sharpe_rf0": float(r.mean() / sd * np.sqrt(sessions_per_year)) if sd > 0 else float("nan"),
        "max_drawdown": max_drawdown(daily["equity"]),
        # traded notional (buys + sells) per year, as a multiple of equity; costs are charged on this amount
        "turnover_per_year": float(daily["turnover"].sum() / years),
        # conventional one-way turnover = half the traded notional (protocol section 11)
        "one_way_turnover_per_year": float(daily["turnover"].sum() / years / 2),
        "n_rebalances": int(daily["rebalance"].sum()),
        "total_cost": float(daily["cost"].sum()),
    }
    res["cost_drag_ann"] = res["ann_return_gross"] - res["ann_return_net"]
    if bench is not None:
        b = bench.reindex(daily.index)
        if b.isna().any():
            raise ValueError("benchmark does not cover the strategy dates")
        act = (net - b).iloc[1:]
        te = float(act.std(ddof=1) * np.sqrt(sessions_per_year))
        eq_b = float(np.prod(1 + b.to_numpy()))
        res.update(
            {
                "bench_ann_return": eq_b ** (1 / years) - 1,
                "active_ann_return_geometric": res["ann_return_net"] - (eq_b ** (1 / years) - 1),
                "active_mean_ann": float(act.mean() * sessions_per_year),
                "tracking_error": te,
                "information_ratio": float(act.mean() * sessions_per_year / te) if te > 0 else float("nan"),
            }
        )
    return res
