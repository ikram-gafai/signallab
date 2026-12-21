from __future__ import annotations

import pandas as pd

from signallab.data.process import Panel
from signallab.validation.quality import calendar_gaps, quality_report, report_markdown

from .conftest import ASSETS, MARKET


def mutated(panel: Panel, field: str, ticker: str, rows: slice, value: float) -> Panel:
    f = {k: v.copy() for k, v in panel.fields.items()}
    f[field].iloc[rows, f[field].columns.get_loc(ticker)] = value
    return Panel(panel.calendar, f, panel.synthetic)


def test_clean_synthetic_panel_has_no_warnings(panel):
    rep = quality_report(panel, ASSETS, MARKET)
    assert rep["warnings"] == []
    assert rep["per_ticker"]["XLB"]["split_events"]  # the fixture records one split event


def test_detects_ohlc_inconsistency(panel):
    p = mutated(panel, "high", "XLE", slice(10, 12), 0.01)
    rep = quality_report(p, ASSETS, MARKET)
    assert rep["per_ticker"]["XLE"]["ohlc_inconsistent_sessions"] == 2
    assert any("XLE" in w and "High/Low" in w for w in rep["warnings"])


def test_detects_zero_volume_and_stale_closes(panel):
    p = mutated(panel, "volume", "XLF", slice(5, 6), 0.0)
    p = mutated(p, "close", "XLI", slice(100, 106), 33.0)
    rep = quality_report(p, ASSETS, MARKET)
    assert rep["per_ticker"]["XLF"]["zero_volume_sessions"] == 1
    assert rep["per_ticker"]["XLI"]["longest_identical_close_run"] >= 6


def test_detects_extreme_returns(panel):
    p = mutated(panel, "tr_close", "XLK", slice(200, 201), float(panel["tr_close"]["XLK"].iloc[199] * 1.5))
    rep = quality_report(p, ASSETS, MARKET)
    assert len(rep["per_ticker"]["XLK"]["extreme_return_sessions"]) >= 1


def test_calendar_gap_classification():
    cal = pd.DatetimeIndex(["2001-09-07", "2001-09-10", "2001-09-17", "2003-01-02", "2003-01-10"])
    gaps = calendar_gaps(cal)
    assert gaps[0]["known"] == "September 11 attacks"
    assert gaps[-1]["known"] is None and gaps[-1]["calendar_days"] == 8


def test_markdown_flags_synthetic(panel):
    rep = quality_report(panel, ASSETS, MARKET)
    md = report_markdown(rep, {"panel_sha256": "x", "dropped_non_common_sessions": {}}, {"source": "s"})
    assert "SYNTHETIC" in md and "| XLB |" in md
