"""Circular block bootstrap for monthly series (IC, paired differences of period returns)."""

from __future__ import annotations

from typing import Any

import numpy as np


def circular_block_indices(n: int, block: int, reps: int, seed: int) -> np.ndarray:
    """``reps x n`` index matrix: blocks of ``block`` consecutive observations (wrapping), random starts."""
    if n < 2 or block < 1:
        raise ValueError("need n >= 2 and block >= 1")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(reps, -1)[:, :n]


def bootstrap_mean(x: np.ndarray, block: int, reps: int, seed: int, conf: float = 0.95) -> dict[str, Any]:
    x = np.asarray(x, dtype="float64")
    if np.isnan(x).any():
        raise ValueError("NaN in bootstrap input")
    idx = circular_block_indices(len(x), block, reps, seed)
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return {
        "estimate": float(x.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": len(x),
        "block": block,
        "replicates": reps,
        "seed": seed,
        "share_reps_le_0": float((means <= 0).mean()),
    }


def paired_difference(
    a: np.ndarray, b: np.ndarray, block: int, reps: int, seed: int, conf: float = 0.95
) -> dict[str, Any]:
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        raise ValueError("paired series must have equal length")
    return bootstrap_mean(a - b, block, reps, seed, conf)
