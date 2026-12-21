"""Transparent daily backtester.

Conventions (protocol section 10):
- ``targets`` holds target weights indexed by **signal date** (information up to that session's close).
- A target is executed at the price of the session ``lag`` sessions later (lag >= 1; lag = 0 is rejected,
  so a same-bar fill is impossible). With ``price = tr_open`` and lag 1 this is the next open.
- Session return of a held position is the total-return change of the execution price series between
  consecutive sessions. On an execution session the *old* weights earn the return into that price; the new
  weights start earning only from the next session (no double counting of the execution-session return).
- Costs: turnover = sum |w_target - w_drifted| (initial purchase included); cost = turnover * bps / 1e4 of
  equity, charged at execution. Cash (1 - sum w) earns ``cash_rate`` = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class BacktestError(ValueError):
    pass


@dataclass
class BacktestResult:
    daily: pd.DataFrame  # date, gross_ret, cost, net_ret, equity, turnover, rebalance
    weights: pd.DataFrame  # post-trade weights on each execution session
    periods: pd.DataFrame  # per holding period (execution to next execution): net and gross returns

    @property
    def net(self) -> pd.Series:
        return self.daily["net_ret"]


def run_backtest(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    cost_bps: float,
    lag: int = 1,
    end: pd.Timestamp | None = None,
    long_only: bool = True,
    cash_rate: float = 0.0,
) -> BacktestResult:
    if lag < 1:
        raise BacktestError("execution lag must be >= 1 session (no same-bar execution)")
    if cash_rate != 0.0:
        raise BacktestError("non-zero cash rate is not implemented (protocol: cash earns 0)")
    if list(targets.columns) != list(prices.columns):
        raise BacktestError(f"target columns {list(targets.columns)} != price columns {list(prices.columns)}")
    if targets.isna().any().any():
        raise BacktestError("target weights contain NaN")
    if not targets.index.is_monotonic_increasing or targets.index.duplicated().any():
        raise BacktestError("target dates must be unique and increasing")
    cal = pd.DatetimeIndex(prices.index)
    missing = targets.index.difference(cal)
    if len(missing):
        raise BacktestError(f"signal dates not in the price calendar: {list(missing[:3])}")
    gross = targets.abs().sum(axis=1)
    if long_only:
        if (targets < -1e-12).any().any():
            raise BacktestError("negative weight in a long-only backtest")
        if (targets.sum(axis=1) > 1 + 1e-9).any():
            raise BacktestError("long-only weights sum to more than 1 (leverage)")
    elif (gross > 2 + 1e-9).any():
        raise BacktestError("gross exposure above 2")

    pos = {d: i for i, d in enumerate(cal)}
    exec_pos = {pos[d] + lag: d for d in targets.index}
    if max(exec_pos) >= len(cal):
        raise BacktestError("last signal has no execution session inside the data")
    for e, s in exec_pos.items():
        if cal[e] <= s:
            raise BacktestError("execution session must be strictly after the signal session")
    start = min(exec_pos)
    stop = len(cal) - 1 if end is None else pos[pd.Timestamp(end)]
    if stop < max(exec_pos):
        raise BacktestError("backtest end precedes the last execution")
    px = prices.to_numpy(dtype="float64")
    w = np.zeros(px.shape[1])
    equity = 1.0
    c = cost_bps / 1e4
    rows, wrows = [], []
    for i in range(start, stop + 1):
        r_p = 0.0
        if i > start:
            held = w != 0
            if np.isnan(px[i, held]).any() or np.isnan(px[i - 1, held]).any():
                raise BacktestError(f"missing price for a held asset on {cal[i].date()}")
            r = np.where(held, px[i] / np.where(held, px[i - 1], 1.0) - 1, 0.0)
            r_p = float(np.dot(w, r))
            if 1 + r_p <= 0:
                raise BacktestError(f"portfolio wiped out on {cal[i].date()}")
            w = w * (1 + r) / (1 + r_p)
        cost = turnover = 0.0
        is_reb = i in exec_pos
        if is_reb:
            tgt = targets.loc[exec_pos[i]].to_numpy(dtype="float64")
            turnover = float(np.abs(tgt - w).sum())
            cost = turnover * c
            w = tgt.copy()
            wrows.append(pd.Series(w, index=prices.columns, name=cal[i]))
        equity *= (1 + r_p) * (1 - cost)
        rows.append((cal[i], r_p, cost, (1 + r_p) * (1 - cost) - 1, equity, turnover, is_reb))
    daily = pd.DataFrame(rows, columns=["date", "gross_ret", "cost", "net_ret", "equity", "turnover", "rebalance"])
    daily = daily.set_index("date")
    weights = pd.DataFrame(wrows)
    return BacktestResult(daily, weights, holding_periods(daily))


def holding_periods(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound daily returns into holding periods that start at each execution session.

    The execution session itself carries the *previous* period's last return and the new period's cost, so
    period k = (cost at its execution) x (returns of the following sessions up to and including the next
    execution session).
    """
    reb = daily.index[daily["rebalance"].to_numpy()]
    out = []
    for k, d in enumerate(reb):
        end = reb[k + 1] if k + 1 < len(reb) else daily.index[-1]
        seg = daily.loc[(daily.index > d) & (daily.index <= end)]
        g = float(np.prod(1 + seg["gross_ret"].to_numpy()) - 1)
        cost = float(daily.loc[d, "cost"])
        n = float((1 - cost) * (1 + g) - 1)
        out.append((d, end, g, n, cost, float(daily.loc[d, "turnover"])))
    return pd.DataFrame(out, columns=["exec_date", "end_date", "gross_ret", "net_ret", "cost", "turnover"])
