"""Derive the processed analysis panel from raw vendor files.

Steps (all deterministic): read raw CSVs -> blocking integrity checks -> common session calendar
(intersection over tickers) -> explicit total-return indices from split-adjusted prices and ex-date cash
dividends -> one long CSV ``processed/panel.csv`` + ``processed/manifest.json`` (input and output hashes).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import file_sha256
from .acquire import RAW_COLUMNS, verify_raw

PANEL_COLUMNS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "tr_close",
    "tr_open",
]
PRICE_COLS = ["open", "high", "low", "close", "adj_close"]


class DataIntegrityError(ValueError):
    """A blocking data problem: the pipeline stops rather than silently repairing it."""


def read_raw(raw_dir: Path, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = pd.read_csv(raw_dir / f"{t}.csv", dtype={"date": str})
        if list(df.columns) != RAW_COLUMNS:
            raise DataIntegrityError(f"{t}: unexpected columns {list(df.columns)}")
        out[t] = df
    return out


def blocking_checks(ticker: str, df: pd.DataFrame) -> None:
    """Problems that make the series unusable. Raise instead of repairing."""
    dates = pd.to_datetime(df["date"], format="%Y-%m-%d")
    if dates.duplicated().any():
        dup = df.loc[dates.duplicated(keep=False), "date"].tolist()[:5]
        raise DataIntegrityError(f"{ticker}: duplicate session dates {dup}")
    if not dates.is_monotonic_increasing:
        raise DataIntegrityError(f"{ticker}: dates are not sorted")
    if df[["open", "close"]].isna().any().any():
        raise DataIntegrityError(f"{ticker}: missing open/close values")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        bad = df.loc[(df[["open", "high", "low", "close"]] <= 0).any(axis=1), "date"].tolist()[:5]
        raise DataIntegrityError(f"{ticker}: non-positive prices on {bad}")
    if (df["dividends"] < 0).any():
        raise DataIntegrityError(f"{ticker}: negative dividends")


def total_return_index(price: pd.Series, dividends: pd.Series) -> pd.Series:
    """TR[t] = TR[t-1] * (P[t] + D[t]) / P[t-1], TR[first] = 1.

    ``D[t]`` is the cash dividend with ex-date t. A holder from session t-1 (open or close) is entitled to it,
    so the dividend is added to the ex-date price, which has already dropped by roughly that amount.
    """
    p = price.to_numpy(dtype="float64")
    d = dividends.to_numpy(dtype="float64")
    factor = np.ones_like(p)
    factor[1:] = (p[1:] + d[1:]) / p[:-1]
    return pd.Series(np.cumprod(factor), index=price.index, name=price.name)


@dataclass(frozen=True)
class CalendarReport:
    common_sessions: int
    dropped_sessions: dict[str, list[str]]  # ticker -> sessions present for that ticker but not common


def common_calendar(
    frames: dict[str, pd.DataFrame], min_start: str | None = None
) -> tuple[pd.DatetimeIndex, CalendarReport]:
    sets = {t: set(df["date"]) for t, df in frames.items()}
    start = max(df["date"].iloc[0] for df in frames.values())
    if min_start is not None:
        start = max(start, min_start)
    common = sorted(set.intersection(*sets.values()))
    common = [d for d in common if d >= start]
    union_after = {d for s in sets.values() for d in s if d >= start}
    dropped = {t: sorted(d for d in union_after - set(common) if d in sets[t]) for t in frames}
    return pd.DatetimeIndex(pd.to_datetime(common)), CalendarReport(
        len(common), {t: v for t, v in dropped.items() if v}
    )


def build_panel(frames: dict[str, pd.DataFrame], min_start: str | None = None) -> tuple[pd.DataFrame, CalendarReport]:
    for t, df in frames.items():
        blocking_checks(t, df)
    cal, rep = common_calendar(frames, min_start)
    keep = set(cal.strftime("%Y-%m-%d"))
    parts = []
    for t, df in frames.items():
        sub = df[df["date"].isin(keep)].reset_index(drop=True).copy()
        # Dividends on dropped (non-common) sessions are carried to the next common session so no cash is lost.
        dropped_div = df.loc[~df["date"].isin(keep) & (df["date"] >= min(keep)), ["date", "dividends"]]
        for _, row in dropped_div[dropped_div["dividends"] > 0].iterrows():
            nxt = sub.index[sub["date"] > row["date"]]
            if len(nxt):
                sub.loc[nxt[0], "dividends"] += row["dividends"]
        sub["tr_close"] = total_return_index(sub["close"], sub["dividends"]).to_numpy()
        sub["tr_open"] = total_return_index(sub["open"], sub["dividends"]).to_numpy()
        sub.insert(1, "ticker", t)
        parts.append(sub)
    panel = pd.concat(parts, ignore_index=True)[PANEL_COLUMNS]
    panel = panel.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    return panel, rep


def process(raw_dir: Path, processed_dir: Path, tickers: list[str], min_start: str | None = None) -> dict[str, Any]:
    prov = verify_raw(raw_dir)
    frames = read_raw(raw_dir, tickers)
    panel, rep = build_panel(frames, min_start)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out = processed_dir / "panel.csv"
    panel.to_csv(out, index=False, lineterminator="\n", float_format="%.12g")
    manifest = {
        "synthetic": bool(prov.get("synthetic", False)),
        "source": prov.get("source"),
        "raw_sha256": {t: prov["files"][t]["sha256"] for t in tickers},
        "panel_file": out.name,
        "panel_sha256": file_sha256(out),
        "rows": len(panel),
        "tickers": tickers,
        "first_session": str(panel["date"].iloc[0]),
        "last_session": str(panel["date"].iloc[-1]),
        "common_sessions": rep.common_sessions,
        "dropped_non_common_sessions": rep.dropped_sessions,
        "total_return_rule": "TR[t] = TR[t-1] * (P[t] + D[t]) / P[t-1] on split-adjusted open and close",
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


@dataclass(frozen=True)
class Panel:
    """Wide (session x ticker) views of the processed panel."""

    calendar: pd.DatetimeIndex
    fields: dict[str, pd.DataFrame]
    synthetic: bool

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.fields[name]

    def truncated(self, last: pd.Timestamp) -> Panel:
        cal = self.calendar[self.calendar <= last]
        return Panel(cal, {k: v.loc[cal] for k, v in self.fields.items()}, self.synthetic)


def panel_from_long(long: pd.DataFrame, synthetic: bool = False) -> Panel:
    long = long.copy()
    long["date"] = pd.to_datetime(long["date"])
    fields = {}
    for c in PANEL_COLUMNS[2:]:
        w = long.pivot(index="date", columns="ticker", values=c).sort_index()
        w.columns.name = None
        fields[c] = w.astype("float64")
    cal = pd.DatetimeIndex(fields["close"].index)
    return Panel(cal, fields, synthetic)


def load_panel(processed_dir: Path, verify: bool = True) -> Panel:
    manifest = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    path = processed_dir / manifest["panel_file"]
    if verify and file_sha256(path) != manifest["panel_sha256"]:
        raise DataIntegrityError(f"{path} does not match its recorded SHA-256")
    long = pd.read_csv(path, dtype={"date": str, "ticker": str})
    return panel_from_long(long, synthetic=bool(manifest.get("synthetic", False)))
