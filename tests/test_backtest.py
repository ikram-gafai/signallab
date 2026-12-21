"""Hand-calculated backtests that the engine must reproduce exactly, plus guards against common errors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.backtesting.engine import BacktestError, run_backtest

from .conftest import toy_prices

PX = toy_prices({"A": [100.0, 110.0, 99.0, 99.0], "B": [50.0, 50.0, 55.0, 60.0]})
D = PX.index


def targets(rows: dict[int, list[float]]) -> pd.DataFrame:
    return pd.DataFrame([v for v in rows.values()], index=D[list(rows)], columns=["A", "B"], dtype="float64")


def test_single_asset_hand_example_and_no_same_bar_return():
    r = run_backtest(PX, targets({0: [1.0, 0.0]}), cost_bps=10)
    d = r.daily
    # Executed at the d1 price: the +10% move from d0 to d1 must NOT be earned.
    assert d.index[0] == D[1]
    assert d["gross_ret"].tolist() == [0.0, pytest.approx(-0.1), 0.0]
    assert d["equity"].iloc[-1] == pytest.approx(0.999 * 0.9, abs=1e-15)
    assert d["turnover"].iloc[0] == 1.0 and d["cost"].iloc[0] == pytest.approx(0.001)


def test_two_asset_drift_rebalance_and_costs_hand_example():
    r = run_backtest(PX, targets({0: [0.5, 0.5], 2: [0.0, 1.0]}), cost_bps=10)
    e1 = 0.999
    e2 = e1 * (1 + 0.5 * -0.1 + 0.5 * 0.1)
    w2 = np.array([0.5 * 0.9, 0.5 * 1.1])
    rB3 = 60 / 55 - 1
    rp3 = w2[1] * rB3
    w3 = np.array([w2[0], w2[1] * (1 + rB3)]) / (1 + rp3)
    turn = abs(0 - w3[0]) + abs(1 - w3[1])
    e3 = e2 * (1 + rp3) * (1 - turn * 0.001)
    assert r.daily["equity"].to_numpy() == pytest.approx([e1, e2, e3], abs=1e-15)
    assert r.daily["turnover"].iloc[-1] == pytest.approx(turn, abs=1e-15)
    assert r.weights.iloc[-1].tolist() == [0.0, 1.0]


def test_zero_cost_equals_weighted_price_relatives():
    r = run_backtest(PX, targets({0: [0.0, 1.0]}), cost_bps=0)
    assert r.daily["equity"].iloc[-1] == pytest.approx(60 / 50)


def test_cost_scales_linearly_with_turnover():
    lo = run_backtest(PX, targets({0: [0.5, 0.5], 1: [1.0, 0.0]}), cost_bps=5)
    hi = run_backtest(PX, targets({0: [0.5, 0.5], 1: [1.0, 0.0]}), cost_bps=25)
    assert (hi.daily["cost"] / lo.daily["cost"]).dropna()[lo.daily["cost"] > 0].to_numpy() == pytest.approx(5.0)
    assert lo.daily["turnover"].sum() == hi.daily["turnover"].sum()


def test_holding_periods_compound_to_final_equity():
    r = run_backtest(PX, targets({0: [0.5, 0.5], 1: [1.0, 0.0]}), cost_bps=10)
    assert np.prod(1 + r.periods["net_ret"].to_numpy()) == pytest.approx(r.daily["equity"].iloc[-1], abs=1e-15)
    assert len(r.periods) == 2


def test_cash_earns_zero():
    r = run_backtest(PX, targets({0: [0.5, 0.0]}), cost_bps=0)
    assert r.daily["equity"].iloc[-1] == pytest.approx(1 + 0.5 * (99 / 110 - 1))


def test_long_short_accounting():
    r = run_backtest(PX, targets({0: [1.0, -1.0]}), cost_bps=0, long_only=False)
    # d2: rA=-0.1, rB=+0.1 -> -0.2
    assert r.daily["gross_ret"].iloc[1] == pytest.approx(-0.2)
    with pytest.raises(BacktestError, match="negative weight"):
        run_backtest(PX, targets({0: [1.0, -1.0]}), cost_bps=0)


def test_lag_two_executes_later():
    r = run_backtest(PX, targets({0: [1.0, 0.0]}), cost_bps=0, lag=2)
    assert r.daily.index[0] == D[2] and r.daily["equity"].iloc[-1] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "bad,msg",
    [
        (lambda t: t.rename(columns={"B": "C"}), "columns"),
        (lambda t: t.iloc[:, ::-1], "columns"),
        (lambda t: t.assign(A=np.nan), "NaN"),
        (lambda t: t.assign(A=0.8, B=0.8), "leverage"),
        (lambda t: t.set_axis([pd.Timestamp("2019-12-25")]), "not in the price calendar"),
    ],
)
def test_input_guards(bad, msg):
    with pytest.raises(BacktestError, match=msg):
        run_backtest(PX, bad(targets({0: [0.5, 0.5]})), cost_bps=0)


def test_same_bar_execution_is_rejected():
    with pytest.raises(BacktestError, match="lag"):
        run_backtest(PX, targets({0: [1.0, 0.0]}), cost_bps=0, lag=0)


def test_signal_on_last_session_has_no_execution():
    with pytest.raises(BacktestError, match="no execution session"):
        run_backtest(PX, targets({3: [1.0, 0.0]}), cost_bps=0)


def test_missing_price_of_held_asset_raises():
    px = PX.copy()
    px.iloc[2, 0] = np.nan
    with pytest.raises(BacktestError, match="missing price"):
        run_backtest(px, targets({0: [1.0, 0.0]}), cost_bps=0)


def test_unsorted_or_duplicate_signals_rejected():
    t = targets({1: [1.0, 0.0], 0: [0.0, 1.0]})
    with pytest.raises(BacktestError, match="increasing"):
        run_backtest(PX, t, cost_bps=0)


def test_end_before_last_execution_rejected():
    with pytest.raises(BacktestError, match="end precedes"):
        run_backtest(PX, targets({0: [1.0, 0.0], 2: [0.0, 1.0]}), cost_bps=0, end=D[2])
