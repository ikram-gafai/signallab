"""Checks on the committed results (run offline; no market data needed)."""

from __future__ import annotations

import json
import tomllib

import pandas as pd
import pytest

from signallab.config import PROJECT_ROOT, SELECTION_FILE
from signallab.evaluation.verify import check_manifest
from signallab.pipeline import classify

R = PROJECT_ROOT / "results"
pytestmark = pytest.mark.skipif(not (R / "manifest.json").exists(), reason="no committed results")


def j(rel: str):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def test_manifest_hashes_match():
    assert check_manifest(R) == []


def test_selection_file_matches_validation_record(cfg):
    with open(SELECTION_FILE, "rb") as f:
        sel = tomllib.load(f)
    rec = j("validation/selection.json")
    assert sel["research_config_sha256"] == cfg.digest
    for m in ("ridge", "xgboost"):
        assert {k: v for k, v in sel[m].items()} == rec["selected"][m]
    assert rec["validation_signals"] == {"first": "2009-12-31", "last": "2018-10-31", "n": 107}


def test_test_predictions_cover_protocol_window():
    e = j("test/primary/experiment.json")
    assert (e["first_signal"], e["last_signal"], e["n_signals"]) == ("2018-12-31", "2026-10-30", 95)
    for folds in e["folds"].values():
        for f in folds:
            assert f["max_train_label_end"] < f["cutoff"]
            assert f["train_last"] < f["cutoff"]
    p = pd.read_csv(R / "test" / "primary" / "predictions" / "xgboost.csv")
    assert p.groupby("date").size().eq(9).all() and p["date"].nunique() == 95


def test_test_models_used_frozen_hyperparameters():
    sel = j("validation/selection.json")["selected"]
    e = j("test/primary/experiment.json")
    for f in e["folds"]["xgboost"]:
        assert {k: f["params"][k] for k in ("max_depth", "n_estimators", "min_child_weight")} == {
            k: sel["xgboost"][k] for k in ("max_depth", "n_estimators", "min_child_weight")
        }
    assert all(f["params"]["alpha"] == sel["ridge"]["alpha"] for f in e["folds"]["ridge"])


def test_decision_follows_predeclared_rule():
    d = j("evaluation/decision.json")
    for v in d["comparisons"].values():
        assert v["outcome"] == classify(v["ic_difference"], v["monthly_net_return_difference"])
    assert d["cost_bps"] == 5.0 and d["bootstrap"]["replicates"] == 10000


def test_no_same_session_execution_in_saved_backtests():
    per = pd.read_csv(R / "backtests" / "primary" / "xgboost_periods.csv", parse_dates=["exec_date"])
    sig = pd.to_datetime(pd.read_csv(R / "test" / "primary" / "predictions" / "xgboost.csv")["date"].unique())
    assert len(per) == len(sig)
    assert (per["exec_date"].to_numpy() > pd.DatetimeIndex(sorted(sig)).to_numpy()).all()


def test_results_files_do_not_contain_raw_prices():
    """Licensing: committed results hold derived values only (no OHLCV columns)."""
    for p in R.rglob("*.csv"):
        header = p.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert not {"open", "high", "low", "close", "volume", "adj_close"} & set(header), p
