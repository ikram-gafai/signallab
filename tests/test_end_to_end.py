"""Offline end-to-end runs of the CLI on synthetic fixtures (positive and negative controls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from signallab.cli import main
from signallab.pipeline import StageLockError

from .conftest import SMALL_CONFIG

pytestmark = pytest.mark.slow


def run_pipeline(root: Path, signal: float, seed: int = 7) -> dict:
    g = [
        "--config",
        str(SMALL_CONFIG),
        "--data-dir",
        str(root / "data"),
        "--results-dir",
        str(root / "results"),
        "--reports-dir",
        str(root / "reports"),
        "--selection-file",
        str(root / "sel.toml"),
    ]
    assert (
        main(
            [
                *g,
                "prepare-data",
                "--synthetic",
                "--synthetic-end",
                "2007-12-28",
                "--signal-strength",
                str(signal),
                "--seed",
                str(seed),
            ]
        )
        == 0
    )
    assert main([*g, "validate-data"]) == 0
    assert main([*g, "build-features"]) == 0
    assert main([*g, "train", "--stage", "validation"]) == 0
    assert main([*g, "train", "--stage", "test", "--allow-uncommitted-selection"]) == 0
    assert main([*g, "backtest"]) == 0
    assert main([*g, "evaluate"]) == 0
    assert main([*g, "report"]) == 0
    return json.loads((root / "results" / "evaluation" / "decision.json").read_text())


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("planted")
    return root, run_pipeline(root, signal=1.5)


@pytest.fixture(scope="module")
def noise(tmp_path_factory):
    root = tmp_path_factory.mktemp("noise")
    return root, run_pipeline(root, signal=0.0, seed=11)


def test_positive_control_detects_planted_signal(planted):
    _, d = planted
    sm = json.loads((planted[0] / "results" / "evaluation" / "signal_metrics.json").read_text())
    for m in ("ridge", "xgboost", "momentum_12_1"):
        assert sm["primary"][m]["mean_ic_bootstrap"]["ci_low"] > 0, m
    assert set(d["comparisons"]) == {"ridge_vs_momentum_12_1", "xgboost_vs_momentum_12_1"}


def test_negative_control_finds_no_reliable_signal(noise):
    root, d = noise
    sm = json.loads((root / "results" / "evaluation" / "signal_metrics.json").read_text())
    for m in ("ridge", "xgboost"):
        b = sm["primary"][m]["mean_ic_bootstrap"]
        assert abs(b["estimate"]) < 0.15, m
    assert all(c["outcome"] != "ML improved over the baseline" for c in d["comparisons"].values())


def test_outputs_are_complete(planted):
    root, _ = planted
    r = root / "results"
    for p in (
        "data_quality/report.md",
        "validation/grid.csv",
        "validation/selection.json",
        "test/primary/predictions/xgboost.csv",
        "test/horizon_5/predictions/ridge.csv",
        "backtests/primary/summary.json",
        "backtests/long_short/summary.json",
        "backtests/next_close_execution/xgboost_daily.csv",
        "evaluation/decision.json",
        "manifest.json",
    ):
        assert (r / p).exists(), p
    s = json.loads((r / "backtests" / "primary" / "summary.json").read_text())
    assert {"equal_weight", "momentum_12_1", "low_vol", "ridge", "xgboost", "spy_buy_hold"} == set(s["strategies"])


def test_report_builds_all_figures_and_tables(planted):
    root, _ = planted
    figs = sorted(p.name for p in (root / "reports" / "figures").glob("*.svg"))
    assert len(figs) == 7 and figs[0].startswith("fig1_")
    md = (root / "results" / "summary" / "results_tables.md").read_text(encoding="utf-8")
    assert "Pre-registered decision" in md and "simulated backtests" in md


def test_verify_results_passes_and_detects_tampering(planted):
    root, _ = planted
    g = [
        "--config",
        str(SMALL_CONFIG),
        "--data-dir",
        str(root / "data"),
        "--results-dir",
        str(root / "results"),
        "--selection-file",
        str(root / "sel.toml"),
    ]
    assert main([*g, "verify-results", "--refit"]) == 0
    f = root / "results" / "test" / "primary" / "predictions" / "ridge.csv"
    original = f.read_text()
    f.write_text(original.replace("2006", "2016", 1))
    try:
        assert main([*g, "verify-results"]) == 1
    finally:
        f.write_text(original)


def test_test_stage_is_locked_without_selection(planted, tmp_path):
    root, _ = planted
    g = [
        "--config",
        str(SMALL_CONFIG),
        "--data-dir",
        str(root / "data"),
        "--results-dir",
        str(tmp_path),
        "--selection-file",
        str(tmp_path / "missing.toml"),
    ]
    with pytest.raises(StageLockError):
        main([*g, "train", "--stage", "test", "--allow-uncommitted-selection"])


def test_selection_from_other_config_is_rejected(planted, tmp_path):
    root, _ = planted
    sel = tmp_path / "sel.toml"
    sel.write_text((root / "sel.toml").read_text().replace('research_config_sha256 = "', 'research_config_sha256 = "0'))
    g = [
        "--config",
        str(SMALL_CONFIG),
        "--data-dir",
        str(root / "data"),
        "--results-dir",
        str(tmp_path / "r"),
        "--selection-file",
        str(sel),
    ]
    with pytest.raises(StageLockError, match="different research configuration"):
        main([*g, "train", "--stage", "test", "--allow-uncommitted-selection"])


def test_validation_never_trains_on_test_period(planted):
    root, _ = planted
    meta = json.loads((root / "results" / "validation" / "selection.json").read_text())
    assert meta["validation_signals"]["last"] < "2005-01-03"
    for ex in ("primary", "horizon_63"):
        e = json.loads((root / "results" / "test" / ex / "experiment.json").read_text())
        for folds in e["folds"].values():
            for f in folds:
                assert f["max_train_label_end"] < f["cutoff"]
