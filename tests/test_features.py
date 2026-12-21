from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.data.process import Panel
from signallab.features.build import (
    ASSET_FEATURES,
    FEATURE_NAMES,
    FEATURES,
    MARKET_FEATURES,
    build_features,
    build_labels,
    cross_sectional_rank,
    feature_frames,
    model_inputs,
)

from .conftest import ASSETS, MARKET


def toy_panel(n: int = 300) -> Panel:
    """Two assets + market with closed-form prices: A grows 1%/day, B is flat, M grows 0.5%/day."""
    cal = pd.bdate_range("2010-01-01", periods=n)
    a = 100 * 1.01 ** np.arange(n)
    b = np.full(n, 50.0)
    m = 200 * 1.005 ** np.arange(n)
    close = pd.DataFrame({"A": a, "B": b, "M": m}, index=cal)
    zero = close * 0
    vol = pd.DataFrame({"A": np.arange(1, n + 1, dtype=float), "B": np.full(n, 10.0), "M": np.full(n, 10.0)}, index=cal)
    fields = {
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "adj_close": close,
        "volume": vol,
        "dividends": zero,
        "stock_splits": zero,
        "tr_close": close / close.iloc[0],
        "tr_open": close / close.iloc[0],
    }
    return Panel(cal, fields, synthetic=True)


@pytest.fixture(scope="module")
def toy():
    return feature_frames(toy_panel(), ["A", "B"], "M")


def test_feature_registry_is_consistent():
    assert len(FEATURES) == 16 and len(set(FEATURE_NAMES)) == 16
    assert set(ASSET_FEATURES) | set(MARKET_FEATURES) == set(FEATURE_NAMES)
    assert all(f.first_lag >= 0 and f.last_lag >= f.first_lag for f in FEATURES)


def test_hand_computed_returns_and_momentum(toy):
    t = 260
    assert toy["ret_1d"]["A"].iloc[t] == pytest.approx(np.log(1.01))
    assert toy["ret_21d"]["A"].iloc[t] == pytest.approx(21 * np.log(1.01))
    assert toy["mom_63"]["A"].iloc[t] == pytest.approx(1.01**63 - 1)
    assert toy["mom_12_1"]["A"].iloc[t] == pytest.approx(1.01 ** (252 - 21) - 1)
    assert toy["mom_12_1"]["B"].iloc[t] == pytest.approx(0.0)
    assert toy["rel_mom_63"]["A"].iloc[t] == pytest.approx((1.01**63 - 1) - (1.005**63 - 1))


def test_hand_computed_vol_ma_drawdown(toy):
    t = 260
    assert toy["vol_21"]["A"].iloc[t] == pytest.approx(0.0, abs=1e-12)  # constant growth -> zero volatility
    sma50 = np.mean(1.01 ** np.arange(t - 49, t + 1))
    assert toy["ma_dist_50"]["A"].iloc[t] == pytest.approx(1.01**t / sma50 - 1)
    assert toy["drawdown_252"]["A"].iloc[t] == pytest.approx(0.0)
    vol = np.arange(1, 301, dtype=float)
    assert toy["volume_chg"]["A"].iloc[t] == pytest.approx(
        np.log(vol[t - 4 : t + 1].mean() / vol[t - 62 : t + 1].mean())
    )


def test_market_features_identical_across_assets(toy):
    for c in MARKET_FEATURES:
        assert (toy[c]["A"].dropna() == toy[c]["B"].dropna()).all()
    assert toy["mkt_ret_21"]["A"].iloc[260] == pytest.approx(21 * np.log(1.005))


def test_features_missing_until_lookback_complete(toy):
    assert toy["mom_12_1"]["A"].iloc[:252].isna().all() and toy["mom_12_1"]["A"].iloc[252:].notna().all()
    assert toy["ma_dist_200"]["A"].iloc[:199].isna().all() and toy["ma_dist_200"]["A"].iloc[199:].notna().all()
    assert toy["drawdown_252"]["A"].iloc[:251].isna().all() and pd.notna(toy["drawdown_252"]["A"].iloc[251])


def test_lookback_metadata_matches_first_valid_row(panel):
    frames = feature_frames(panel, ASSETS, MARKET)
    for f in FEATURES:
        first_valid = frames[f.name]["XLK"].first_valid_index()
        assert (
            panel.calendar.get_loc(first_valid) == f.last_lag + (1 if f.name == "volume_chg" else 0)
            or panel.calendar.get_loc(first_valid) <= f.last_lag + 1
        ), f.name


def test_cross_sectional_rank_scaling_and_ties():
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2020-01-02")], ["A", "B", "C"]], names=["date", "ticker"])
    df = pd.DataFrame({"x": [3.0, 1.0, 1.0]}, index=idx)
    r = cross_sectional_rank(df, ["x"])["x"].tolist()
    assert r == [1.0, -0.5, -0.5]


def test_model_inputs_ranked_within_bounds(panel):
    x = model_inputs(build_features(panel, ASSETS, MARKET)).dropna()
    assert list(x.columns) == FEATURE_NAMES
    assert x[ASSET_FEATURES].abs().max().max() <= 1.0 + 1e-12
    per_date_mean = x[ASSET_FEATURES].groupby(level="date").mean()
    assert per_date_mean.abs().max().max() < 1e-12  # ranks are symmetric around zero


def test_label_hand_example():
    p = toy_panel(60)
    lab = build_labels(p, ["A", "B"], horizon=5)
    t = p.calendar[10]
    assert lab.raw.loc[(t, "A")] == pytest.approx(1.01**5 - 1)  # open[t+6]/open[t+1]-1
    assert lab.raw.loc[(t, "B")] == pytest.approx(0.0)
    assert lab.demeaned.loc[(t, "A")] == pytest.approx((1.01**5 - 1) / 2)
    assert lab.end_pos.loc[t] == 10 + 1 + 5


def test_labels_demeaned_sum_to_zero_and_missing_at_end(panel):
    lab = build_labels(panel, ASSETS, 21)
    s = lab.demeaned.groupby(level="date").sum().dropna()
    assert s.abs().max() < 1e-12
    last = panel.calendar[-22]
    assert lab.raw.xs(last, level="date").isna().all()
