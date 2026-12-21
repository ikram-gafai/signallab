from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from signallab.data.acquire import RAW_COLUMNS
from signallab.data.process import (
    DataIntegrityError,
    blocking_checks,
    build_panel,
    common_calendar,
    load_panel,
    process,
    total_return_index,
)
from signallab.data.synthetic import write_synthetic_raw


def raw(dates, close, open_=None, div=None):
    n = len(dates)
    open_ = close if open_ is None else open_
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": np.maximum(open_, close) + 0.1,
            "low": np.minimum(open_, close) - 0.1,
            "close": close,
            "adj_close": close,
            "volume": [100.0] * n,
            "dividends": div if div is not None else [0.0] * n,
            "stock_splits": [0.0] * n,
        }
    )[RAW_COLUMNS]


def test_total_return_index_hand_example():
    # P: 100 -> 99 (ex-div 2.0) -> 101.  Factors: 1, (99+2)/100 = 1.01, 101/99.
    tr = total_return_index(pd.Series([100.0, 99.0, 101.0]), pd.Series([0.0, 2.0, 0.0]))
    np.testing.assert_allclose(tr.to_numpy(), [1.0, 1.01, 1.01 * 101 / 99], rtol=0, atol=1e-15)


def test_total_return_differs_from_price_return_only_by_dividends():
    tr = total_return_index(pd.Series([50.0, 51.0, 52.0]), pd.Series([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(tr.to_numpy(), [1, 51 / 50, 52 / 50])


@pytest.mark.parametrize(
    "mutate,msg",
    [
        (lambda d: d.assign(date=["2020-01-02", "2020-01-02", "2020-01-06"]), "duplicate"),
        (lambda d: d.assign(date=["2020-01-03", "2020-01-02", "2020-01-06"]), "not sorted"),
        (lambda d: d.assign(close=[1.0, 0.0, 1.0]), "non-positive"),
        (lambda d: d.assign(open=[1.0, np.nan, 1.0]), "missing"),
        (lambda d: d.assign(dividends=[0.0, -0.1, 0.0]), "negative dividends"),
    ],
)
def test_blocking_checks_raise(mutate, msg):
    good = raw(["2020-01-02", "2020-01-03", "2020-01-06"], [1.0, 1.1, 1.2])
    blocking_checks("X", good)
    with pytest.raises(DataIntegrityError, match=msg):
        blocking_checks("X", mutate(good))


def test_common_calendar_is_intersection_and_reports_dropped():
    a = raw(["2020-01-02", "2020-01-03", "2020-01-06"], [1.0, 1.1, 1.2])
    b = raw(["2020-01-02", "2020-01-06"], [2.0, 2.2])
    cal, rep = common_calendar({"A": a, "B": b})
    assert list(cal.strftime("%Y-%m-%d")) == ["2020-01-02", "2020-01-06"]
    assert rep.dropped_sessions == {"A": ["2020-01-03"]}


def test_dividend_on_dropped_session_is_carried_forward():
    a = raw(["2020-01-02", "2020-01-03", "2020-01-06"], [10.0, 10.0, 10.0], div=[0.0, 0.5, 0.0])
    b = raw(["2020-01-02", "2020-01-06"], [2.0, 2.0])
    long, _ = build_panel({"A": a, "B": b})
    a_rows = long[long["ticker"] == "A"]
    assert a_rows["dividends"].tolist() == [0.0, 0.5]
    assert a_rows["tr_close"].iloc[-1] == pytest.approx(1.05)


def test_process_writes_hashes_and_load_verifies(tmp_path):
    tick = ["AAA", "BBB"]
    write_synthetic_raw(tmp_path / "raw", tick, start="2000-01-03", end="2000-06-30")
    man = process(tmp_path / "raw", tmp_path / "processed", tick)
    assert man["synthetic"] is True and man["rows"] == 2 * man["common_sessions"]
    p = load_panel(tmp_path / "processed")
    assert list(p["close"].columns) == tick and p.synthetic
    text = (tmp_path / "processed" / "panel.csv").read_text()
    (tmp_path / "processed" / "panel.csv").write_text(text.replace("AAA", "AAB", 1))
    with pytest.raises(DataIntegrityError, match="SHA-256"):
        load_panel(tmp_path / "processed")


def test_processing_is_deterministic(tmp_path):
    tick = ["AAA", "BBB"]
    write_synthetic_raw(tmp_path / "raw", tick, start="2000-01-03", end="2000-06-30")
    m1 = process(tmp_path / "raw", tmp_path / "p1", tick)
    m2 = process(tmp_path / "raw", tmp_path / "p2", tick)
    assert m1["panel_sha256"] == m2["panel_sha256"]
    assert json.loads((tmp_path / "p1" / "manifest.json").read_text())["raw_sha256"] == m1["raw_sha256"]


def test_total_return_vs_vendor_adjustment_differs_only_on_ex_dates(panel):
    """Yahoo-style back-adjustment gives C[t]/(C[t-1]-D) on an ex-date; our rule gives (C[t]+D)/C[t-1].
    They agree to second order in D/C: identical on other days, within a few bp on ex-dates."""
    tr = panel["tr_close"]["XLK"].pct_change().iloc[1:]
    adj = panel["adj_close"]["XLK"].pct_change().iloc[1:]
    ex = panel["dividends"]["XLK"].iloc[1:] > 0
    assert (tr - adj)[~ex].abs().max() < 1e-12
    assert 0 < (tr - adj)[ex].abs().max() < 5e-4
