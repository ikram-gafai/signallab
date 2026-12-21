"""Leakage tests: perturbing the future must not change the past.

Features dated <= t and walk-forward predictions of folds whose training cut-off and prediction dates all
precede the perturbation must be bit-identical after an arbitrary change to later prices and volumes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.data.process import Panel
from signallab.features.build import FEATURE_NAMES, build_features, build_labels, model_inputs
from signallab.models.estimators import RidgeModel, XGBoostModel
from signallab.models.walkforward import Fold, make_folds, schedule, training_mask, walk_forward

from .conftest import ASSETS, MARKET

CUT = pd.Timestamp("2002-06-03")


def perturb_after(panel: Panel, cut: pd.Timestamp, seed: int = 99) -> Panel:
    rng = np.random.default_rng(seed)
    f = {k: v.copy() for k, v in panel.fields.items()}
    after = panel.calendar > cut
    shock = pd.DataFrame(
        np.exp(rng.normal(0, 0.2, size=(after.sum(), f["close"].shape[1]))),
        index=panel.calendar[after],
        columns=f["close"].columns,
    )
    for k in ("open", "high", "low", "close", "adj_close", "tr_close", "tr_open"):
        f[k].loc[after] = f[k].loc[after] * shock
    f["volume"].loc[after] = f["volume"].loc[after] * 7.0
    return Panel(panel.calendar, f, panel.synthetic)


def test_features_before_cut_are_bit_identical(panel):
    a = build_features(panel, ASSETS, MARKET)
    b = build_features(perturb_after(panel, CUT), ASSETS, MARKET)
    past = a.index.get_level_values("date") <= CUT
    pd.testing.assert_frame_equal(a[past], b[past], check_exact=True)
    assert not a[~past].dropna().equals(b[~past].dropna())  # the perturbation is real


def test_model_inputs_before_cut_are_bit_identical(panel):
    a = model_inputs(build_features(panel, ASSETS, MARKET))
    b = model_inputs(build_features(perturb_after(panel, CUT), ASSETS, MARKET))
    past = a.index.get_level_values("date") <= CUT
    pd.testing.assert_frame_equal(a[past], b[past], check_exact=True)


def test_each_feature_ignores_a_single_future_spike(panel):
    """Spike one session; every feature dated before it must be unchanged (per-feature isolation)."""
    spike = panel.calendar[700]
    f = {k: v.copy() for k, v in panel.fields.items()}
    for k in ("close", "tr_close", "volume"):
        f[k].loc[spike] *= 3.0
    b = build_features(Panel(panel.calendar, f, True), ASSETS, MARKET)
    a = build_features(panel, ASSETS, MARKET)
    before = a.index.get_level_values("date") < spike
    for c in FEATURE_NAMES:
        pd.testing.assert_series_equal(a.loc[before, c], b.loc[before, c], check_exact=True)
        changed_at = (a[c] != b[c]) & a[c].notna()
        assert not changed_at[before].any(), c


def test_labels_only_depend_on_window(panel):
    a = build_labels(panel, ASSETS, 21)
    b = build_labels(perturb_after(panel, CUT), ASSETS, 21)
    cut_pos = panel.calendar.get_loc(CUT)
    safe = panel.calendar[: cut_pos - 21]  # label end t+22 <= cut
    pd.testing.assert_series_equal(a.raw.loc[safe], b.raw.loc[safe], check_exact=True)


@pytest.mark.parametrize(
    "factory", [lambda: RidgeModel(alpha=10.0), lambda: XGBoostModel(max_depth=2, n_estimators=30, min_child_weight=20)]
)
def test_walk_forward_predictions_unchanged_for_folds_before_perturbation(panel, factory):
    sched = schedule(panel.calendar, "monthly")
    sig = sched[(sched >= "2001-12-31") & (sched <= "2003-10-31")]
    folds = make_folds(panel.calendar, sig)
    wf_cut = pd.Timestamp("2003-01-15")
    pert = perturb_after(panel, wf_cut)

    def run(p: Panel):
        x = model_inputs(build_features(p, ASSETS, MARKET))
        lab = build_labels(p, ASSETS, 21)
        return walk_forward(x, lab, p.calendar, folds, factory, 5, pd.Timestamp("2000-01-03")).predictions

    a, b = run(panel), run(pert)
    # Fold 2002 (cut-off 2001-12-31) predicts 2001-12-31..2002-11-29, all before the perturbation: identical.
    early = a["fold"] == 2002
    assert a.loc[early, "date"].max() < wf_cut
    np.testing.assert_array_equal(a.loc[early, "score"].to_numpy(), b.loc[early, "score"].to_numpy())
    # Fold 2003 (cut-off 2002-12-31) was trained before the perturbation: its prediction for the cut-off date
    # is identical, while its predictions for later dates (perturbed features) change.
    f3 = a["fold"] == 2003
    pre = f3 & (a["date"] <= wf_cut)
    np.testing.assert_array_equal(a.loc[pre, "score"].to_numpy(), b.loc[pre, "score"].to_numpy())
    post = f3 & (a["date"] > wf_cut)
    assert not np.array_equal(a.loc[post, "score"].to_numpy(), b.loc[post, "score"].to_numpy())


def test_training_mask_enforces_purge_and_embargo(panel):
    cal = panel.calendar
    lab = build_labels(panel, ASSETS, 21)
    dates = cal
    pos = np.arange(len(cal))
    fold = Fold(2003, cal[900], 900, cal[[900]])
    m = training_mask(dates, pos, lab.end_pos.to_numpy(), fold, 5, pd.Timestamp("2000-01-03"))
    assert (lab.end_pos.to_numpy()[m] <= 900 - 5).all()
    assert pos[m].max() == 900 - 5 - 22
    assert dates[m].min() >= pd.Timestamp("2000-01-03")
    w = training_mask(dates, pos, lab.end_pos.to_numpy(), fold, 5, pd.Timestamp("2000-01-03"), window=300)
    assert pos[w].min() == 601 and w.sum() < m.sum()
