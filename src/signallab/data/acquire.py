"""Acquire raw daily bars and record provenance.

Raw files are written once per ticker to ``<data_dir>/raw/<TICKER>.csv`` in a fixed column order, together
with ``<data_dir>/raw/provenance.json`` (request, library version, collection time, row counts, SHA-256).
Nothing in ``raw/`` is modified afterwards; ``process.py`` derives ``processed/`` from it.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import file_sha256

RAW_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits"]
YF_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}


def normalise_vendor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a yfinance ``history`` frame to the raw schema with naive session dates.

    Yahoo stamps daily bars at 00:00 exchange time (America/New_York). The session date is that local date;
    we drop the timezone only after converting to exchange time so no bar shifts to the previous day.
    """
    missing = [c for c in YF_COLUMN_MAP if c not in df.columns]
    if missing:
        raise ValueError(f"vendor frame lacks columns {missing}")
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    out = df.rename(columns=YF_COLUMN_MAP)[list(YF_COLUMN_MAP.values())].copy()
    out.insert(0, "date", idx.normalize().strftime("%Y-%m-%d"))
    out = out.reset_index(drop=True)
    for c in RAW_COLUMNS[1:]:
        out[c] = out[c].astype("float64")
    return out[RAW_COLUMNS]


def write_raw_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[RAW_COLUMNS].to_csv(path, index=False, lineterminator="\n", float_format="%.10g")


def make_yf_fetch(impersonate: str | None) -> Callable[[str, str, str], pd.DataFrame]:
    """yfinance fetcher. ``impersonate`` selects the curl_cffi browser profile of the HTTP session that yfinance
    uses (yfinance's own default is "chrome"; on the collection machine only the "safari" profile could connect,
    see docs/DATA.md). ``None`` keeps yfinance's default session."""

    def fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
        return _yf_fetch(ticker, start, end, impersonate)

    return fetch


def _yf_fetch(ticker: str, start: str, end: str, impersonate: str | None = None) -> pd.DataFrame:
    import yfinance as yf  # imported lazily: only acquisition needs network access

    session: Any = None
    if impersonate:
        from curl_cffi import requests as curl_requests

        session = curl_requests.Session(impersonate=impersonate)
    df = yf.Ticker(ticker, session=session).history(
        start=start, end=end, interval="1d", auto_adjust=False, actions=True, repair=False, raise_errors=True
    )
    if df is None or df.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    return df


def acquire(
    tickers: Iterable[str],
    start: str,
    end_exclusive: str,
    raw_dir: Path,
    fetch: Callable[[str, str, str], pd.DataFrame] | None = None,
    source: str = "yahoo_finance_via_yfinance",
    overwrite: bool = False,
    impersonate: str | None = None,
) -> dict[str, Any]:
    """Download each ticker, write raw CSVs and provenance.json. Returns the provenance document."""
    injected = fetch is not None
    fetch = fetch or make_yf_fetch(impersonate)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prov_path = raw_dir / "provenance.json"
    if prov_path.exists() and not overwrite:
        raise FileExistsError(f"{prov_path} exists; raw data is write-once (pass --overwrite to re-collect)")
    files: dict[str, Any] = {}
    for t in tickers:
        frame = normalise_vendor_frame(fetch(t, start, end_exclusive))
        path = raw_dir / f"{t}.csv"
        write_raw_csv(frame, path)
        files[t] = {
            "file": path.name,
            "sha256": file_sha256(path),
            "rows": len(frame),
            "first_date": str(frame["date"].iloc[0]),
            "last_date": str(frame["date"].iloc[-1]),
        }
    try:
        import yfinance

        lib_version = getattr(yfinance, "__version__", "unknown")
    except ImportError:  # pragma: no cover - only with an injected fetcher
        lib_version = "not-installed"
    doc = {
        "source": source,
        "synthetic": False,
        "library": "yfinance",
        "library_version": "injected-fetcher" if injected else lib_version,
        "http_session": None if injected else f"curl_cffi impersonate={impersonate or 'yfinance default'}",
        "request": {
            "start": start,
            "end_exclusive": end_exclusive,
            "interval": "1d",
            "auto_adjust": False,
            "actions": True,
            "repair": False,
        },
        "collected_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "price_semantics": (
            "open/high/low/close: split-adjusted, NOT dividend-adjusted; adj_close: split- and "
            "dividend-adjusted (Yahoo back-adjustment); dividends: cash per share on ex-date"
        ),
        "licence_note": ("Yahoo Finance data, personal/non-commercial use; not redistributed in this repository"),
        "files": files,
    }
    prov_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc


def verify_raw(raw_dir: Path) -> dict[str, Any]:
    """Re-hash raw files against provenance.json; raises on any mismatch."""
    prov = json.loads((raw_dir / "provenance.json").read_text(encoding="utf-8"))
    for t, meta in prov["files"].items():
        got = file_sha256(raw_dir / meta["file"])
        if got != meta["sha256"]:
            raise ValueError(f"raw file for {t} changed since collection: {got} != {meta['sha256']}")
    return dict(prov)
