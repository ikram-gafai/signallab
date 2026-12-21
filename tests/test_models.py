from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.models.estimators import (
    ConstantModel,
    FeatureScoreModel,
    RidgeModel,
    XGBoostModel,
    complexity_key,
    make_baseline,
    make_xgb,
    xgb_grid,
)


@pytest.fixture
def xy(rng):
    x = pd.DataFrame(rng.normal(size=(500, 3)), columns=["a", "b", "c"])
    y = pd.Series(2 * x["a"] - x["b"] + rng.normal(0, 0.1, 500))
    return x, y


def test_baselines_need_no_training(xy):
    x, y = xy
    assert (ConstantModel().fit(x, y).predict(x) == 0).all()
    m = FeatureScoreModel("b", -1.0)
    np.testing.assert_array_equal(m.predict(x), -x["b"].to_numpy())
    assert make_baseline("low_vol").params == {"feature": "vol_63", "sign": -1.0}
    with pytest.raises(KeyError):
        make_baseline("oracle")


def test_ridge_recovers_linear_relation_and_uses_training_statistics_only(xy):
    x, y = xy
    m = RidgeModel(alpha=1.0).fit(x, y)
    imp = m.importance()
    assert imp["a"] > 1.5 and imp["b"] < -0.8 and abs(imp["c"]) < 0.1
    shifted = x + 100.0  # prediction rows far from the training distribution
    p1 = m.predict(shifted)
    m2 = RidgeModel(alpha=1.0).fit(x, y)
    np.testing.assert_allclose(m2.predict(shifted), p1)  # no re-estimation of scaling on prediction rows


def test_ridge_rejects_column_mismatch(xy):
    x, y = xy
    m = RidgeModel(alpha=1.0).fit(x, y)
    with pytest.raises(ValueError):
        m.predict(x[["b", "a", "c"]])


def test_xgboost_is_deterministic_and_seed_sensitive(xy):
    x, y = xy
    a = XGBoostModel(max_depth=2, n_estimators=30, min_child_weight=5, seed=1).fit(x, y).predict(x)
    b = XGBoostModel(max_depth=2, n_estimators=30, min_child_weight=5, seed=1).fit(x, y).predict(x)
    c = XGBoostModel(max_depth=2, n_estimators=30, min_child_weight=5, seed=2).fit(x, y).predict(x)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.corrcoef(a, y)[0, 1] > 0.9


def test_xgboost_predict_before_fit_raises(xy):
    with pytest.raises(RuntimeError):
        XGBoostModel(max_depth=2, n_estimators=3, min_child_weight=1).predict(xy[0])


def test_grid_and_complexity_tie_rule(cfg):
    grid = xgb_grid(cfg.raw["models"]["xgboost"])
    assert len(grid) == 8
    simplest = min(grid, key=lambda hp: complexity_key("xgboost", hp))
    assert simplest == {"max_depth": 2, "n_estimators": 100, "min_child_weight": 200}
    assert min([{"alpha": 1.0}, {"alpha": 100.0}], key=lambda hp: complexity_key("ridge", hp)) == {"alpha": 100.0}
    m = make_xgb(cfg.raw["models"]["xgboost"], simplest)
    assert m.params["seed"] == 2026 and m.params["nthread"] == 1
