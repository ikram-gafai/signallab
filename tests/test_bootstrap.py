from __future__ import annotations

import numpy as np
import pytest

from signallab.evaluation.bootstrap import bootstrap_mean, circular_block_indices, paired_difference


def test_indices_are_wrapping_blocks():
    idx = circular_block_indices(10, 3, 50, 1)
    assert idx.shape == (50, 10) and idx.min() >= 0 and idx.max() <= 9
    first = idx[:, 1] - idx[:, 0]
    assert set(np.mod(first, 10)) == {1}  # consecutive within a block (mod n)


def test_deterministic_given_seed(rng):
    x = rng.normal(size=60)
    assert bootstrap_mean(x, 6, 500, 2026) == bootstrap_mean(x, 6, 500, 2026)


def test_interval_contains_estimate_and_shrinks_with_n(rng):
    small = bootstrap_mean(rng.normal(0.1, 1, 40), 4, 2000, 1)
    large = bootstrap_mean(rng.normal(0.1, 1, 4000), 4, 2000, 1)
    assert small["ci_low"] <= small["estimate"] <= small["ci_high"]
    assert (large["ci_high"] - large["ci_low"]) < (small["ci_high"] - small["ci_low"]) / 5


def test_paired_difference_of_identical_series_is_zero(rng):
    x = rng.normal(size=30)
    d = paired_difference(x, x, 3, 200, 0)
    assert d["estimate"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_input_validation():
    with pytest.raises(ValueError):
        bootstrap_mean(np.array([1.0, np.nan]), 2, 10, 0)
    with pytest.raises(ValueError):
        paired_difference(np.ones(3), np.ones(4), 2, 10, 0)
