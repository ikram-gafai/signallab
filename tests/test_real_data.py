"""Checks that need the downloaded real data (skipped when data/processed is absent, e.g. in CI)."""

from __future__ import annotations

import json

import pytest

from signallab.config import PROJECT_ROOT
from signallab.data.process import load_panel
from signallab.pipeline import Study

from .conftest import REAL_PROCESSED, real_data_available

pytestmark = [pytest.mark.data, pytest.mark.skipif(not real_data_available(), reason="real data not prepared")]


@pytest.fixture(scope="module")
def study(cfg):
    return Study(cfg, load_panel(REAL_PROCESSED))


def test_panel_matches_committed_hash():
    want = json.loads((PROJECT_ROOT / "results" / "data_quality" / "processed_manifest.json").read_text())
    got = json.loads((REAL_PROCESSED / "manifest.json").read_text())
    assert got["panel_sha256"] == want["panel_sha256"]


def test_calendar_and_signal_windows_match_protocol(study):
    assert study.calendar[0].strftime("%Y-%m-%d") == "1998-12-22"
    assert study.calendar[-1].strftime("%Y-%m-%d") == "2026-12-18"
    v = study.validation_signals(21)
    t = study.test_signals(21, "monthly")
    assert (v[0].strftime("%F"), v[-1].strftime("%F"), len(v)) == ("2009-12-31", "2018-10-31", 107)
    assert (t[0].strftime("%F"), t[-1].strftime("%F"), len(t)) == ("2018-12-31", "2026-10-30", 95)
    assert study.backtest_end(t, "monthly").strftime("%F") == "2026-12-01"


def test_features_complete_from_first_sample_date(study):
    x, _ = study.inputs(21)
    rows = x[x.index.get_level_values("date") >= "2000-01-03"]
    assert not rows.isna().any().any()
