"""Rebalance schedules, chronological folds, purge/embargo and walk-forward fitting.

A fold is one execution year. Its training cut-off ``c`` is its first signal date; a training row dated s
is eligible only if its label is fully observed ``embargo`` sessions before c:  end_pos(s) <= pos(c) - embargo.
No row dated after c is ever used for that fold, so predictions for a fold cannot depend on later data.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..features.build import Labels
from .estimators import ScoreModel


def schedule(calendar: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Signal dates = last session of each month / ISO week / quarter."""
    s = calendar.to_series()
    if freq == "monthly":
        key = s.dt.to_period("M")
    elif freq == "weekly":
        key = s.dt.to_period("W-SUN")
    elif freq == "quarterly":
        key = s.dt.to_period("Q")
    else:
        raise ValueError(f"unknown rebalance frequency {freq!r}")
    last = s.groupby(key.to_numpy()).max()
    return pd.DatetimeIndex(last.sort_values().to_numpy())


def next_session(calendar: pd.DatetimeIndex, d: pd.Timestamp) -> pd.Timestamp | None:
    pos = calendar.get_loc(d)
    assert isinstance(pos, int)
    return calendar[pos + 1] if pos + 1 < len(calendar) else None


def evaluation_signals(
    calendar: pd.DatetimeIndex,
    sched: pd.DatetimeIndex,
    first_exec: pd.Timestamp,
    last_signal_max: pd.Timestamp | None,
    horizon: int,
) -> pd.DatetimeIndex:
    """Signal dates whose execution is on/after ``first_exec`` and whose holding period (to the execution of
    the next scheduled signal) and label both end inside the data."""
    out = []
    pos = {d: i for i, d in enumerate(calendar)}
    n = len(calendar)
    for k, d in enumerate(sched):
        i = pos[d]
        if i + 1 >= n or calendar[i + 1] < first_exec:
            continue
        if last_signal_max is not None and d > last_signal_max:
            continue
        if k + 1 >= len(sched) or pos[sched[k + 1]] + 1 >= n:
            continue
        if i + 1 + horizon >= n:
            continue
        out.append(d)
    return pd.DatetimeIndex(out)


@dataclass(frozen=True)
class Fold:
    year: int
    cutoff: pd.Timestamp
    cutoff_pos: int
    predict_dates: pd.DatetimeIndex


def make_folds(calendar: pd.DatetimeIndex, signals: pd.DatetimeIndex) -> list[Fold]:
    """Group signal dates by the calendar year of their execution session (annual retraining)."""
    pos = {d: i for i, d in enumerate(calendar)}
    exec_year = pd.Series([calendar[pos[d] + 1].year for d in signals], index=signals)
    folds = []
    for y, grp in exec_year.groupby(exec_year.to_numpy()):
        dates = pd.DatetimeIndex(grp.index).sort_values()
        folds.append(Fold(int(y), dates[0], pos[dates[0]], dates))
    return folds


def training_mask(
    dates: pd.DatetimeIndex,
    calendar_pos: np.ndarray,
    end_pos: np.ndarray,
    fold: Fold,
    embargo: int,
    first_sample: pd.Timestamp,
    window: int | None = None,
) -> np.ndarray:
    """Boolean mask over candidate training rows (purge + embargo + optional rolling window)."""
    m = (end_pos <= fold.cutoff_pos - embargo) & (dates >= first_sample) & (calendar_pos < fold.cutoff_pos)
    if window is not None:
        m &= calendar_pos > fold.cutoff_pos - window
    return np.asarray(m)


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame  # date, ticker, fold, score, fwd_ret, fwd_ret_demeaned
    folds: list[dict[str, Any]]
    importance: pd.DataFrame  # fold x feature


def walk_forward(
    x: pd.DataFrame,
    labels: Labels,
    calendar: pd.DatetimeIndex,
    folds: list[Fold],
    factory: Callable[[], ScoreModel],
    embargo: int,
    first_sample: pd.Timestamp,
    window: int | None = None,
) -> WalkForwardResult:
    """Fit one model per fold on eligible rows, predict the fold's signal dates."""
    pos_of = pd.Series(np.arange(len(calendar)), index=calendar)
    y = labels.demeaned.reindex(x.index)
    complete = x.notna().all(axis=1) & y.notna()
    xt, yt = x[complete], y[complete]
    t_dates = pd.DatetimeIndex(xt.index.get_level_values("date"))
    t_pos = pos_of.reindex(t_dates).to_numpy()
    t_end = labels.end_pos.reindex(t_dates).to_numpy()
    preds, meta, imps = [], [], []
    for f in folds:
        mask = training_mask(t_dates, t_pos, t_end, f, embargo, first_sample, window)
        if mask.sum() == 0:
            raise ValueError(f"fold {f.year}: no eligible training rows")
        model = factory().fit(xt[mask], yt[mask])
        px = x[x.index.get_level_values("date").isin(f.predict_dates)]
        if px.isna().any().any():
            bad = px[px.isna().any(axis=1)].index[:3].tolist()
            raise ValueError(f"fold {f.year}: missing features on prediction rows {bad}")
        score = model.predict(px)
        out = pd.DataFrame(
            {
                "date": px.index.get_level_values("date"),
                "ticker": px.index.get_level_values("ticker"),
                "fold": f.year,
                "score": score,
            }
        )
        out["fwd_ret"] = labels.raw.reindex(px.index).to_numpy()
        out["fwd_ret_demeaned"] = labels.demeaned.reindex(px.index).to_numpy()
        preds.append(out)
        tr_dates = t_dates[mask]
        meta.append(
            {
                "fold": f.year,
                "cutoff": f.cutoff.strftime("%Y-%m-%d"),
                "n_train_rows": int(mask.sum()),
                "train_first": tr_dates.min().strftime("%Y-%m-%d"),
                "train_last": tr_dates.max().strftime("%Y-%m-%d"),
                "max_train_label_end": calendar[int(t_end[mask].max())].strftime("%Y-%m-%d"),
                "n_predict_dates": len(f.predict_dates),
                "params": model.params,
            }
        )
        imps.append(pd.Series(model.importance(), name=f.year))
    pred = pd.concat(preds, ignore_index=True)
    imp = pd.DataFrame(imps) if any(len(s) for s in imps) else pd.DataFrame()
    return WalkForwardResult(pred, meta, imp)
