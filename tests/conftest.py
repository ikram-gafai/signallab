"""Shared fixtures. Everything here is synthetic and offline; no test needs network access."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signallab.config import PROJECT_ROOT, ResearchConfig, load_research_config
from signallab.data.process import Panel, build_panel, panel_from_long
from signallab.data.synthetic import synthetic_frames

ASSETS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
MARKET = "SPY"
SMALL_CONFIG = PROJECT_ROOT / "tests" / "fixtures" / "research_small.toml"
REAL_PROCESSED = PROJECT_ROOT / "data" / "processed"


@pytest.fixture(scope="session")
def cfg() -> ResearchConfig:
    return load_research_config()


@pytest.fixture(scope="session")
def small_cfg() -> ResearchConfig:
    return load_research_config(SMALL_CONFIG)


def make_panel(end: str = "2003-12-31", seed: int = 7, signal_strength: float = 0.0) -> Panel:
    frames = synthetic_frames(
        [*ASSETS, MARKET], start="1998-12-22", end=end, seed=seed, signal_strength=signal_strength
    )
    long, _ = build_panel(frames)
    return panel_from_long(long, synthetic=True)


@pytest.fixture(scope="session")
def panel() -> Panel:
    return make_panel()


def toy_prices(values: dict[str, list[float]], start: str = "2020-01-01") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(next(iter(values.values()))))
    return pd.DataFrame(values, index=idx, dtype="float64")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(123)


def real_data_available() -> bool:
    return (REAL_PROCESSED / "manifest.json").exists()
