# Data: source, provenance, handling and quality

## Source and request

| Item | Value |
|---|---|
| Vendor | Yahoo Finance daily bars (unofficial API) |
| Client | `yfinance` 1.9.0, `Ticker.history(start="1998-12-01", end="2026-12-19", interval="1d", auto_adjust=False, actions=True, repair=False)` |
| Tickers | XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY (traded universe) and SPY (market reference) |
| Collected | 2026-12-21 13:10 UTC (`results/data_quality/raw_provenance.json`) |
| Sessions | 7,041 common sessions, 1998-12-22 to 2026-12-18; no ticker had a session the others lacked |

**HTTP session.** `yfinance` makes its requests through a `curl_cffi` session that presents a browser TLS profile; its default profile is Chrome. On the collection machine, connections with the Chrome profile timed out (also from an ordinary terminal), while the Safari profile connected. The download therefore ran with `signallab prepare-data --yf-impersonate safari`, which passes `curl_cffi.requests.Session(impersonate="safari")` to `yfinance`. The choice is recorded in the provenance file (`http_session`). It changes only how the HTTP connection is made, not the data requested.

## Licensing and what is (not) committed

Yahoo Finance data is provided for personal, non-commercial use, and its terms do not allow redistribution. This repository therefore **does not commit any raw or processed price files**: `data/` is git-ignored. It commits:

- the code to re-collect and re-process them;
- the SHA-256 hash, row count and date range of every raw file (`results/data_quality/raw_provenance.json`), and the hash of the processed panel (`processed_manifest.json`);
- derived research outputs only: model scores, 21-session forward returns at the rebalance dates, and strategy-level daily returns. `tests/test_committed_results.py` asserts that no committed CSV has OHLCV columns.

For anything beyond a personal research prototype, a licensed point-in-time source would be needed (for example CRSP, or exchange or vendor feeds).

## Raw → processed

1. **Raw (write-once).** One CSV per ticker in a fixed schema: `date, open, high, low, close, adj_close, volume, dividends, stock_splits`. Yahoo stamps daily bars at midnight New York time. They are converted to exchange time before the date is taken, so no bar can shift a day (tested). `provenance.json` is written alongside, and `prepare-data` refuses to overwrite it without `--overwrite`.
2. **Blocking checks** (the pipeline stops; nothing is repaired): duplicate dates, unsorted dates, missing open/close, non-positive prices, negative dividends.
3. **Calendar.** The intersection of all tickers' sessions. A dividend on a dropped session would be carried to the next common session. None occurred.
4. **Total return, computed explicitly.** Yahoo's Open/High/Low/Close are split-adjusted but *not* dividend-adjusted. For each ticker:
   - `TR_close[t] = TR_close[t-1] · (Close[t] + Div[t]) / Close[t-1]`;
   - `TR_open[t] = TR_open[t-1] · (Open[t] + Div[t]) / Open[t-1]`;
   - `Div[t]` is the cash dividend with ex-date *t*. A holder from session *t−1* (at the open or the close) is entitled to it.
5. **Output.** `data/processed/panel.csv` (long format) plus `manifest.json`, which holds the raw hashes, the panel hash and the rule used. `load_panel` refuses a panel whose hash does not match.

**Features** use `TR_close` (information at the close). **Labels and backtests** use `TR_open`, because trades execute at the next open. The robustness run with next-close execution uses `TR_close`.

## Cross-check against Yahoo's adjusted close

The daily returns of `TR_close` were compared with the returns of Yahoo's `Adj Close`.

| | median abs. difference | 99th percentile | maximum |
|---|---|---|---|
| range over the 10 tickers | 1.5e-7 | 6e-6 to 3.7e-5 | 1.1e-4 to 1.5e-3 |

The differences are expected. Yahoo back-adjusts multiplicatively, so on an ex-date its return is `C[t]/(C[t-1]−D)`. Our rule gives `(C[t]+D)/C[t-1]`. The two agree to second order in D/C. The synthetic tests show the difference is exactly zero on non-dividend days and a few bp on ex-dates. The largest real differences fall on ex-dates in volatile markets (e.g. XLE on 2020-03-23, 15 bp).

## Quality findings (reported, not repaired)

Full report: [`results/data_quality/report.md`](../results/data_quality/report.md).

- **XLF, 2016-09-19: a "split" of 1.231.** This is how Yahoo encodes the special distribution of XLRE shares when Real Estate was carved out of the Financials fund. Prices are split-adjusted for it, so the series has no artificial drop. Economically, though, XLF lost its REIT holdings that day (see limitations).
- **2-for-1 splits on 2025-12-05** for XLB, XLE, XLK, XLU and XLY. Prices and volumes arrive split-adjusted; the split events are listed only.
- **XLI, 1999-01-26: zero volume** with Open = High = Low = Close. A stale bar. It precedes the first training sample (2000-01-03) but enters early lookback windows.
- **Calendar gaps over 4 days:** 2001-09-10 → 09-17 (9/11), 2006-12-29 → 2007-01-03 (New Year plus the national day of mourning for President Ford), 2012-10-26 → 10-31 (Hurricane Sandy). All are known closures.
- No OHLC inconsistencies, no daily total return beyond ±25 %, and no run of five or more identical closes.

## Reproducibility caveat

A later download may not hash-match this one. Yahoo revises data, back-adjusted columns change with every new dividend, and history can be corrected. `verify-results` re-runs the backtests only when the local panel matches the recorded hash. Otherwise it reports `backtests_recomputed: skipped`. The hash and recomputation checks on the committed results still run without any market data.
