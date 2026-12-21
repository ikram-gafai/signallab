from __future__ import annotations

import json

import pandas as pd
import pytest

from signallab.data.acquire import RAW_COLUMNS, acquire, normalise_vendor_frame, verify_raw


def vendor_frame(tz: str | None = "America/New_York") -> pd.DataFrame:
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    if tz:
        idx = idx.tz_localize(tz)
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [10.5, 11.5],
            "Low": [9.5, 10.5],
            "Close": [10.2, 11.1],
            "Adj Close": [10.0, 11.0],
            "Volume": [100, 200],
            "Dividends": [0.0, 0.1],
            "Stock Splits": [0.0, 0.0],
        },
        index=idx,
    )


def test_normalise_keeps_exchange_session_date():
    out = normalise_vendor_frame(vendor_frame())
    assert list(out.columns) == RAW_COLUMNS
    assert out["date"].tolist() == ["2020-01-02", "2020-01-03"]


def test_normalise_converts_utc_stamps_to_new_york_date():
    # 05:00 UTC on 2 Jan = 00:00 New York on 2 Jan; a naive tz drop would still be right, but 03:00 UTC would not.
    f = vendor_frame(None)
    f.index = pd.DatetimeIndex(["2020-01-02 05:00", "2020-01-03 03:00"]).tz_localize("UTC")
    out = normalise_vendor_frame(f)
    assert out["date"].tolist() == ["2020-01-02", "2020-01-02"]  # second stamp is 22:00 on 2 Jan in New York


def test_normalise_rejects_missing_columns():
    with pytest.raises(ValueError):
        normalise_vendor_frame(vendor_frame().drop(columns=["Dividends"]))


def test_acquire_writes_provenance_and_is_write_once(tmp_path):
    doc = acquire(["AAA", "BBB"], "2020-01-01", "2020-01-04", tmp_path, fetch=lambda t, s, e: vendor_frame())
    prov = json.loads((tmp_path / "provenance.json").read_text())
    assert prov == doc and set(prov["files"]) == {"AAA", "BBB"}
    assert prov["files"]["AAA"]["rows"] == 2 and len(prov["files"]["AAA"]["sha256"]) == 64
    assert prov["request"]["auto_adjust"] is False
    with pytest.raises(FileExistsError):
        acquire(["AAA"], "2020-01-01", "2020-01-04", tmp_path, fetch=lambda t, s, e: vendor_frame())


def test_verify_raw_detects_tampering(tmp_path):
    acquire(["AAA"], "2020-01-01", "2020-01-04", tmp_path, fetch=lambda t, s, e: vendor_frame())
    verify_raw(tmp_path)
    p = tmp_path / "AAA.csv"
    p.write_text(p.read_text().replace("10.2", "10.3"))
    with pytest.raises(ValueError, match="changed since collection"):
        verify_raw(tmp_path)
