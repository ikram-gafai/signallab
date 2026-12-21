from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.features.build import build_features, build_labels, model_inputs
from signallab.models.estimators import ConstantModel, RidgeModel
from signallab.models.walkforward import evaluation_signals, make_folds, next_session, schedule, walk_forward

from .conftest import ASSETS, MARKET


def test_monthly_weekly_quarterly_schedules_are_last_sessions():
    cal = pd.bdate_range("2020-01-01", "2020-06-30").delete([5])  # drop one session
    m = schedule(cal, "monthly")
    assert list(m.strftime("%m-%d")) == ["01-31", "02-28", "03-31", "04-30", "05-29", "06-30"]
    q = schedule(cal, "quarterly")
    assert list(q.strftime("%m-%d")) == ["03-31", "06-30"]
    w = schedule(cal, "weekly")
    assert all(d.day_of_week == 4 or d == cal[-1] for d in w)
    with pytest.raises(ValueError):
        schedule(cal, "daily")


def test_folds_group_by_execution_year():
    cal = pd.bdate_range("2019-11-01", "2021-02-26")
    sig = schedule(cal, "monthly")[1:-1]
    folds = make_folds(cal, sig)
    assert [f.year for f in folds] == [2020, 2021]
    assert folds[0].cutoff == pd.Timestamp("2019-12-31")  # its execution (2020-01-01) falls in 2020
    assert folds[0].predict_dates[-1] == pd.Timestamp("2020-11-30")
    assert next_session(cal, pd.Timestamp("2019-12-31")) == pd.Timestamp("2020-01-01")


def test_evaluation_signals_require_complete_holding_period_and_label():
    cal = pd.bdate_range("2020-01-01", "2020-12-31")
    sig = evaluation_signals(cal, schedule(cal, "monthly"), pd.Timestamp("2020-02-01"), None, 21)
    assert sig[0] == pd.Timestamp("2020-01-31")  # executed 2020-02-03
    # Nov 30 is excluded: its holding period ends at the execution of the Dec 31 signal (2021-01-01, not in data)
    assert sig[-1] == pd.Timestamp("2020-10-30")


def test_walk_forward_never_trains_on_rows_after_cutoff(panel):
    x = model_inputs(build_features(panel, ASSETS, MARKET))
    lab = build_labels(panel, ASSETS, 21)
    sig = schedule(panel.calendar, "monthly")
    sig = sig[(sig >= "2001-12-31") & (sig <= "2003-10-31")]
    res = walk_forward(
        x, lab, panel.calendar, make_folds(panel.calendar, sig), lambda: RidgeModel(1.0), 5, pd.Timestamp("2000-01-03")
    )
    for m in res.folds:
        assert pd.Timestamp(m["train_last"]) < pd.Timestamp(m["cutoff"])
        assert pd.Timestamp(m["max_train_label_end"]) < pd.Timestamp(m["cutoff"])
    assert set(res.predictions["date"]) == set(sig)
    assert res.predictions.groupby("date").size().eq(9).all()


def test_walk_forward_rejects_fold_without_training_rows(panel):
    x = model_inputs(build_features(panel, ASSETS, MARKET))
    lab = build_labels(panel, ASSETS, 21)
    sig = schedule(panel.calendar, "monthly")
    sig = sig[(sig >= "2000-01-31") & (sig <= "2000-03-31")]
    with pytest.raises(ValueError, match="no eligible training rows"):
        walk_forward(
            x, lab, panel.calendar, make_folds(panel.calendar, sig), ConstantModel, 5, pd.Timestamp("2000-01-03")
        )


def test_rolling_window_uses_fewer_rows(panel):
    x = model_inputs(build_features(panel, ASSETS, MARKET))
    lab = build_labels(panel, ASSETS, 21)
    sig = schedule(panel.calendar, "monthly")
    folds = make_folds(panel.calendar, sig[(sig >= "2002-12-31") & (sig <= "2003-06-30")])
    exp = walk_forward(x, lab, panel.calendar, folds, lambda: RidgeModel(1.0), 5, pd.Timestamp("2000-01-03"))
    rol = walk_forward(x, lab, panel.calendar, folds, lambda: RidgeModel(1.0), 5, pd.Timestamp("2000-01-03"), 250)
    assert rol.folds[0]["n_train_rows"] < exp.folds[0]["n_train_rows"]
    assert not np.allclose(rol.predictions["score"], exp.predictions["score"])
