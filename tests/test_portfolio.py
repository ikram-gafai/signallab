from __future__ import annotations

import pandas as pd
import pytest

from signallab.backtesting.portfolio import buy_and_hold, equal_weights, long_short_weights, top_k_weights


def pred(scores: dict[str, float], date: str = "2020-01-31") -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Timestamp(date), "ticker": list(scores), "score": list(scores.values())})


def test_top_k_picks_highest_and_sums_to_one():
    w = top_k_weights(pred({"A": 3, "B": 1, "C": 2, "D": 0}), ["A", "B", "C", "D"], 2)
    assert w.iloc[0].tolist() == [0.5, 0.0, 0.5, 0.0]


def test_ties_broken_by_ticker_ascending():
    w = top_k_weights(pred({"C": 1, "A": 1, "B": 1, "D": 0}), ["A", "B", "C", "D"], 2)
    assert w.iloc[0].tolist() == [0.5, 0.5, 0.0, 0.0]


def test_constant_scores_give_equal_weight():
    w = top_k_weights(pred({"A": 0, "B": 0, "C": 0}), ["A", "B", "C"], 2)
    assert w.iloc[0].tolist() == pytest.approx([1 / 3] * 3)


def test_long_short_dollar_neutral():
    w = long_short_weights(pred({"A": 3, "B": 1, "C": 2, "D": 0}), ["A", "B", "C", "D"], 1)
    assert w.iloc[0].tolist() == [1.0, 0.0, 0.0, -1.0] and w.iloc[0].sum() == 0


def test_nan_score_rejected():
    with pytest.raises(ValueError):
        top_k_weights(pred({"A": float("nan"), "B": 1.0}), ["A", "B"], 1)


def test_equal_and_buy_and_hold_helpers():
    d = pd.DatetimeIndex(["2020-01-31", "2020-02-28"])
    assert equal_weights(d, ["A", "B"]).to_numpy().tolist() == [[0.5, 0.5], [0.5, 0.5]]
    assert buy_and_hold(d[0], ["SPY"], "SPY").iloc[0, 0] == 1.0
