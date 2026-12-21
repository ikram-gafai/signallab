from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from signallab.evaluation.metrics import max_drawdown, per_date_signal, performance, spearman, summarise_signal


def test_spearman_matches_scipy_with_ties(rng):
    a, b = rng.integers(0, 4, 20).astype(float), rng.normal(size=20)
    assert spearman(a, b) == pytest.approx(spearmanr(a, b).statistic)


def test_spearman_constant_is_nan():
    assert np.isnan(spearman(np.ones(5), np.arange(5.0)))


def test_per_date_signal_hand_example():
    p = pd.DataFrame(
        {
            "date": pd.Timestamp("2020-01-31"),
            "ticker": list("ABCD"),
            "score": [4.0, 3.0, 2.0, 1.0],
            "fwd_ret": [0.03, 0.01, 0.0, -0.04],
            "fwd_ret_demeaned": [0.03, 0.01, 0.0, -0.04],
        }
    )
    row = per_date_signal(p, k=1).iloc[0]
    assert row["ic"] == pytest.approx(1.0)
    assert row["top_minus_bottom"] == pytest.approx(0.07)
    assert row["top_hit_rate"] == 1.0 and row["directional_accuracy"] == 1.0
    assert row["mae_zero"] == pytest.approx(np.mean([0.03, 0.01, 0.0, 0.04]))


def test_per_date_signal_skips_unlabelled_rows_and_constant_scores():
    p = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-01-31")] * 3 + [pd.Timestamp("2020-02-28")] * 3,
            "ticker": list("ABC") * 2,
            "score": [0.0] * 6,
            "fwd_ret": [0.1, 0.0, -0.1, np.nan, np.nan, np.nan],
            "fwd_ret_demeaned": [0.1, 0.0, -0.1, np.nan, np.nan, np.nan],
        }
    )
    out = per_date_signal(p, k=1)
    assert len(out) == 1 and np.isnan(out["ic"].iloc[0])
    assert summarise_signal(out, regression=False)["mean_ic"] is None


def test_max_drawdown_hand_example():
    assert max_drawdown(pd.Series([1.1, 0.88, 0.99, 1.2])) == pytest.approx(0.88 / 1.1 - 1)
    assert max_drawdown(pd.Series([0.9, 1.0])) == pytest.approx(-0.1)  # includes the drop from initial capital


def daily(rets, costs=None, turnover=None):
    n = len(rets)
    costs = costs or [0.0] * n
    net = [(1 + r) * (1 - c) - 1 for r, c in zip(rets, costs, strict=True)]
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {
            "gross_ret": rets,
            "cost": costs,
            "net_ret": net,
            "equity": np.cumprod(1 + np.array(net)),
            "turnover": turnover or [0.0] * n,
            "rebalance": [True] + [False] * (n - 1),
        },
        index=idx,
    )


def test_performance_annualisation():
    d = daily([0.0] + [0.001] * 252)
    p = performance(d)
    assert p["sessions"] == 252 and p["years"] == 1.0
    assert p["ann_return_net"] == pytest.approx(1.001**252 - 1)
    assert p["ann_vol"] == pytest.approx(0.0, abs=1e-12)


def test_performance_costs_and_turnover():
    d = daily([0.0] + [0.0] * 252, costs=[0.001] + [0.0] * 252, turnover=[2.0] + [0.0] * 252)
    p = performance(d)
    assert p["ann_return_gross"] == pytest.approx(0.0) and p["ann_return_net"] == pytest.approx(-0.001)
    assert p["cost_drag_ann"] == pytest.approx(0.001) and p["turnover_per_year"] == pytest.approx(2.0)
    assert p["one_way_turnover_per_year"] == pytest.approx(1.0)


def test_active_metrics_against_benchmark(rng):
    r = rng.normal(0.0005, 0.01, 253)
    r[0] = 0
    d = daily(list(r))
    bench = pd.Series(r - 0.0001, index=d.index)
    p = performance(d, bench)
    assert p["active_mean_ann"] == pytest.approx(0.0001 * 252)
    assert p["tracking_error"] == pytest.approx(0.0, abs=1e-12)


def test_ic_by_year_groups_by_execution_fold():
    from signallab.evaluation.metrics import ic_by_year

    pdates = pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-12-31", "2019-01-31", "2019-12-31"]),
            "fold": [2019, 2019, 2020],
            "ic": [0.5, 0.1, -0.2],
        }
    )
    out = ic_by_year(pdates)
    assert out.loc[2019, "mean_ic"] == pytest.approx(0.3) and out.loc[2019, "n"] == 2
    assert 2018 not in out.index
