"""Deterministic synthetic OHLCV fixtures (engineering tests only; never used for any reported result).

The generator writes files in exactly the raw schema produced by ``acquire.py`` so the whole pipeline can
run offline. ``signal_strength`` plants a persistent, learnable cross-sectional drift (positive control);
with ``signal_strength=0`` returns are pure noise (negative control).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import file_sha256
from .acquire import RAW_COLUMNS, write_raw_csv


def synthetic_frames(
    tickers: list[str], start: str = "1998-12-22", end: str = "2008-12-31", seed: int = 7, signal_strength: float = 0.0
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n, m = len(dates), len(tickers)
    # Slowly varying latent drift per asset (AR(1) with long persistence) -> momentum-like predictability.
    drift = np.zeros((n, m))
    for i in range(1, n):
        drift[i] = 0.995 * drift[i - 1] + 0.0004 * rng.standard_normal(m)
    vol = 0.012 * (1 + 0.3 * np.arange(m) / max(m - 1, 1))
    eps = rng.standard_normal((n, m)) * vol
    r_oc = 0.0002 + signal_strength * drift + eps * 0.8  # open->close
    r_co = rng.standard_normal((n, m)) * vol * 0.4  # close->next open (overnight)
    frames: dict[str, pd.DataFrame] = {}
    month = dates.month.to_numpy()
    day = dates.day.to_numpy()
    in_window = np.isin(month, [3, 6, 9, 12]) & (day >= 15) & (day <= 21)
    div_days = np.flatnonzero(in_window & ~np.r_[False, in_window[:-1]])  # first session of each window
    div_days = div_days[div_days > 0]
    for j, t in enumerate(tickers):
        open_ = np.empty(n)
        close = np.empty(n)
        div = np.zeros(n)
        is_div = np.zeros(n, dtype=bool)
        is_div[div_days] = True
        o = 20.0 + 5 * j
        for i in range(n):
            if i > 0:
                o = close[i - 1] * np.exp(r_co[i, j])
                if is_div[i]:
                    div[i] = round(close[i - 1] * 0.004, 4)
                    o -= div[i]  # ex-dividend: the price opens lower by the cash dividend
            open_[i] = o
            close[i] = o * np.exp(r_oc[i, j])
        high = np.maximum(open_, close) * (1 + np.abs(rng.standard_normal(n)) * 0.003)
        low = np.minimum(open_, close) * (1 - np.abs(rng.standard_normal(n)) * 0.003)
        volume = np.round(1e6 * np.exp(0.3 * rng.standard_normal(n)) * (1 + j))
        splits = np.zeros(n)
        if j == 0:
            splits[n // 2] = 2.0  # recorded event only; prices are split-adjusted as Yahoo delivers them
        # Yahoo-style back-adjusted close: multiply history before each ex-date by (1 - D/close_prev).
        factor = np.ones(n)
        for d in div_days:
            factor[:d] *= 1 - div[d] / close[d - 1]
        adj = close * factor
        frames[t] = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": adj,
                "volume": volume,
                "dividends": div,
                "stock_splits": splits,
            }
        )[RAW_COLUMNS]
    return frames


def write_synthetic_raw(raw_dir: Path, tickers: list[str], **kwargs: Any) -> dict[str, Any]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = synthetic_frames(tickers, **kwargs)
    files: dict[str, Any] = {}
    for t, f in frames.items():
        p = raw_dir / f"{t}.csv"
        write_raw_csv(f, p)
        files[t] = {
            "file": p.name,
            "sha256": file_sha256(p),
            "rows": len(f),
            "first_date": str(f["date"].iloc[0]),
            "last_date": str(f["date"].iloc[-1]),
        }
    doc = {
        "source": "SYNTHETIC (signallab.data.synthetic)",
        "synthetic": True,
        "generator_args": kwargs,
        "library": "numpy",
        "library_version": np.__version__,
        "request": {},
        "collected_at_utc": "n/a",
        "files": files,
        "licence_note": "synthetic engineering fixture - not market data",
    }
    (raw_dir / "provenance.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc
