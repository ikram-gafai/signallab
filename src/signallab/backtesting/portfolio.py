"""Turn per-date scores into target weights (indexed by signal date)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _order(scores: pd.Series) -> list[str]:
    """Descending score; ties broken by ticker ascending (deterministic)."""
    df = pd.DataFrame({"ticker": scores.index, "s": scores.to_numpy()})
    if df["s"].isna().any():
        raise ValueError("NaN score")
    return df.sort_values(["s", "ticker"], ascending=[False, True], kind="mergesort")["ticker"].tolist()


def top_k_weights(pred: pd.DataFrame, assets: list[str], k: int, constant_is_equal_weight: bool = True) -> pd.DataFrame:
    """Long-only, 1/k in each of the k highest scores. If every score on a date is identical (the constant
    model), there is no information to rank on, so the portfolio is equal weight across all assets."""
    rows = {}
    for d, g in pred.groupby("date", sort=True):
        s = g.set_index("ticker")["score"].reindex(assets)
        w = pd.Series(0.0, index=assets)
        if constant_is_equal_weight and np.ptp(s.to_numpy()) == 0:
            w[:] = 1.0 / len(assets)
        else:
            w[_order(s)[:k]] = 1.0 / k
        rows[pd.Timestamp(d)] = w
    return pd.DataFrame(rows).T.sort_index()[assets]


def long_short_weights(pred: pd.DataFrame, assets: list[str], k: int) -> pd.DataFrame:
    """+1/k in the top k, -1/k in the bottom k (dollar neutral, gross 2)."""
    rows = {}
    for d, g in pred.groupby("date", sort=True):
        s = g.set_index("ticker")["score"].reindex(assets)
        o = _order(s)
        w = pd.Series(0.0, index=assets)
        if np.ptp(s.to_numpy()) > 0:
            w[o[:k]] = 1.0 / k
            w[o[-k:]] = -1.0 / k
        rows[pd.Timestamp(d)] = w
    return pd.DataFrame(rows).T.sort_index()[assets]


def equal_weights(dates: pd.DatetimeIndex, assets: list[str]) -> pd.DataFrame:
    return pd.DataFrame(1.0 / len(assets), index=dates, columns=assets)


def buy_and_hold(first_date: pd.Timestamp, columns: list[str], asset: str) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=pd.DatetimeIndex([first_date]), columns=columns)
    w[asset] = 1.0
    return w
