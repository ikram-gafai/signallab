"""The machine-readable configuration must agree with the frozen protocol document."""

from __future__ import annotations

import re

import pandas as pd

from signallab.config import PROJECT_ROOT, config_digest

PROTOCOL = (PROJECT_ROOT / "docs" / "RESEARCH_PROTOCOL.md").read_text(encoding="utf-8")


def test_universe_matches_protocol(cfg):
    assert cfg.assets == ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    assert cfg.market == "SPY"
    assert "XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY" in PROTOCOL


def test_dates_and_split_match_protocol(cfg):
    s = cfg.section("split")
    for key in ("validation_first_signal", "test_start_session", "test_first_signal", "test_last_signal"):
        assert s[key] in PROTOCOL, key
    assert pd.Timestamp(s["test_first_signal"]) < pd.Timestamp(s["test_start_session"])
    assert s["embargo_sessions"] == 5 and "5 sessions" in PROTOCOL
    assert cfg.section("data")["download_end_exclusive"] == "2026-12-19" and "2026-12-19" in PROTOCOL


def test_label_costs_execution(cfg):
    assert cfg.horizon == 21 and "*h* = 21" in PROTOCOL
    assert cfg.one_way_bps == 5.0 and "5 bps" in PROTOCOL
    assert cfg.section("costs")["stress_bps"] == [0.0, 10.0, 25.0]
    assert cfg.section("execution")["execution"] == "next_open"
    assert cfg.top_k == 3


def test_model_grids_match_protocol(cfg):
    x = cfg.raw["models"]["xgboost"]
    assert (x["grid_max_depth"], x["grid_n_estimators"], x["grid_min_child_weight"]) == ([2, 4], [100, 400], [20, 200])
    assert "max_depth ∈ {2, 4} × n_estimators ∈ {100, 400} × min_child_weight ∈ {20, 200}" in PROTOCOL
    assert cfg.raw["models"]["ridge"]["grid_alpha"] == [0.1, 1.0, 10.0, 100.0, 1000.0]
    assert x["seed"] == 2026 and x["nthread"] == 1


def test_bootstrap_and_interpretation(cfg):
    b = cfg.section("bootstrap")
    assert (b["block_length_months"], b["replicates"], b["seed"]) == (6, 10000, 2026)
    i = cfg.section("interpretation")
    assert (i["primary_model"], i["primary_baseline"]) == ("xgboost", "momentum_12_1")


def test_robustness_list_is_complete(cfg):
    r = cfg.section("robustness")
    assert r["horizons"] == [5, 63] and r["rolling_window_sessions"] == 1260
    assert r["subperiod_split"] == "2023-01-01" and "2023-01-01" in PROTOCOL
    assert len(re.findall(r"^\d\. ", PROTOCOL.split("## 13.")[1].split("##")[0], flags=re.M)) == 9


def test_digest_is_deterministic(cfg):
    assert cfg.digest == config_digest(cfg.raw)
    assert len(cfg.digest) == 64


def test_small_fixture_config_is_marked(small_cfg):
    text = (PROJECT_ROOT / "tests" / "fixtures" / "research_small.toml").read_text(encoding="utf-8")
    assert text.startswith("# TEST FIXTURE ONLY")
    assert small_cfg.assets == ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
