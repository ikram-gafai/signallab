"""Point-in-time features and forward labels.

Availability rule for every feature: the value dated t is a function of panel rows dated <= t only
(backward-looking rolling windows, ``shift`` with positive lags). ``tests/test_leakage.py`` checks this by
perturbing future rows. Labels are the only forward-looking quantities and are kept in a separate frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.process import Panel

SQRT_252 = float(np.sqrt(252.0))


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # "asset" (cross-sectionally ranked for models) or "market" (same value for all assets)
    first_lag: int  # most recent session used, as a lag (0 = the close of t)
    last_lag: int  # oldest session used
    definition: str


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("ret_1d", "asset", 0, 1, "log TRc[t]/TRc[t-1]"),
    FeatureSpec("ret_5d", "asset", 0, 5, "log TRc[t]/TRc[t-5]"),
    FeatureSpec("ret_21d", "asset", 0, 21, "log TRc[t]/TRc[t-21]"),
    FeatureSpec("mom_63", "asset", 0, 63, "TRc[t]/TRc[t-63]-1"),
    FeatureSpec("mom_126", "asset", 0, 126, "TRc[t]/TRc[t-126]-1"),
    FeatureSpec("mom_12_1", "asset", 21, 252, "TRc[t-21]/TRc[t-252]-1"),
    FeatureSpec("vol_21", "asset", 0, 21, "std(daily log ret, 21) * sqrt(252)"),
    FeatureSpec("vol_63", "asset", 0, 63, "std(daily log ret, 63) * sqrt(252)"),
    FeatureSpec("vol_ratio", "asset", 0, 63, "vol_21 / vol_63"),
    FeatureSpec("volume_chg", "asset", 0, 62, "log(mean(V,5)/mean(V,63))"),
    FeatureSpec("ma_dist_50", "asset", 0, 49, "TRc[t]/mean(TRc,50)-1"),
    FeatureSpec("ma_dist_200", "asset", 0, 199, "TRc[t]/mean(TRc,200)-1"),
    FeatureSpec("drawdown_252", "asset", 0, 251, "TRc[t]/max(TRc,252)-1"),
    FeatureSpec("rel_mom_63", "asset", 0, 63, "mom_63(asset) - mom_63(SPY)"),
    FeatureSpec("mkt_vol_21", "market", 0, 21, "vol_21 of SPY"),
    FeatureSpec("mkt_ret_21", "market", 0, 21, "ret_21d of SPY"),
)
FEATURE_NAMES = [f.name for f in FEATURES]
ASSET_FEATURES = [f.name for f in FEATURES if f.kind == "asset"]
MARKET_FEATURES = [f.name for f in FEATURES if f.kind == "market"]
MAX_LOOKBACK = max(f.last_lag for f in FEATURES)


def feature_frames(panel: Panel, assets: list[str], market: str) -> dict[str, pd.DataFrame]:
    """Wide (session x ticker) frame per feature, for the assets and the market reference."""
    tick = [*assets, market]
    tr = panel["tr_close"][tick]
    vol = panel["volume"][tick]
    lr = np.log(tr / tr.shift(1))
    f: dict[str, pd.DataFrame] = {
        "ret_1d": lr,
        "ret_5d": np.log(tr / tr.shift(5)),
        "ret_21d": np.log(tr / tr.shift(21)),
        "mom_63": tr / tr.shift(63) - 1,
        "mom_126": tr / tr.shift(126) - 1,
        "mom_12_1": tr.shift(21) / tr.shift(252) - 1,
        "vol_21": lr.rolling(21, min_periods=21).std() * SQRT_252,
        "vol_63": lr.rolling(63, min_periods=63).std() * SQRT_252,
        "volume_chg": np.log(vol.rolling(5, min_periods=5).mean() / vol.rolling(63, min_periods=63).mean()),
        "ma_dist_50": tr / tr.rolling(50, min_periods=50).mean() - 1,
        "ma_dist_200": tr / tr.rolling(200, min_periods=200).mean() - 1,
        "drawdown_252": tr / tr.rolling(252, min_periods=252).max() - 1,
    }
    f["vol_ratio"] = f["vol_21"] / f["vol_63"]
    f["rel_mom_63"] = f["mom_63"].sub(f["mom_63"][market], axis=0)
    out = {k: f[k][assets] for k in ASSET_FEATURES}
    out["mkt_vol_21"] = pd.DataFrame({a: f["vol_21"][market] for a in assets})
    out["mkt_ret_21"] = pd.DataFrame({a: f["ret_21d"][market] for a in assets})
    return out


def to_long(frames: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    cols = {n: frames[n].stack(future_stack=True) for n in names}
    long = pd.DataFrame(cols)
    long.index = long.index.set_names(["date", "ticker"])
    return long.sort_index()


def build_features(panel: Panel, assets: list[str], market: str) -> pd.DataFrame:
    """Long frame indexed by (date, ticker) with the 16 raw feature values (NaN where lookback incomplete)."""
    return to_long(feature_frames(panel, assets, market), FEATURE_NAMES)


def cross_sectional_rank(long: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per-date rank scaled to [-1, 1] (average ranks for ties). Uses only same-date values."""
    g = long[cols].groupby(level="date")
    r = g.rank(method="average")
    n = g.transform("count")
    return (2 * (r - 1) / (n - 1).where(n > 1) - 1).astype("float64")


def model_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """Model design matrix: ranked asset features + raw market features."""
    x = cross_sectional_rank(features, ASSET_FEATURES)
    for c in MARKET_FEATURES:
        x[c] = features[c]
    return x[FEATURE_NAMES]


@dataclass(frozen=True)
class Labels:
    raw: pd.Series  # forward open-to-open total return, indexed (date, ticker)
    demeaned: pd.Series  # cross-sectionally demeaned
    end_pos: pd.Series  # calendar position of the label's last price (t + 1 + h), indexed by date
    horizon: int


def build_labels(panel: Panel, assets: list[str], horizon: int) -> Labels:
    tro = panel["tr_open"][assets]
    fwd = tro.shift(-(1 + horizon)) / tro.shift(-1) - 1
    dem = fwd.sub(fwd.mean(axis=1), axis=0)
    raw = fwd.stack(future_stack=True)
    raw.index = raw.index.set_names(["date", "ticker"])
    d = dem.stack(future_stack=True)
    d.index = raw.index
    end_pos = pd.Series(np.arange(len(panel.calendar)) + 1 + horizon, index=panel.calendar, name="label_end_pos")
    return Labels(raw.rename("fwd_ret"), d.rename("fwd_ret_demeaned"), end_pos, horizon)
