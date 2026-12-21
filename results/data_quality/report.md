# Data-quality report

Source: yahoo_finance_via_yfinance (library yfinance 1.9.0), collected 2026-12-21T13:10:13Z.
Request: `{'start': '1998-12-01', 'end_exclusive': '2026-12-19', 'interval': '1d', 'auto_adjust': False, 'actions': True, 'repair': False}`.

Common sessions: **7,041** (1998-12-22 to 2026-12-18). Processed panel SHA-256 `cc3dc51d74ff9396bf0599a67f7381a373ab40c58b2a7dc54c413cd917476a8d`.

Sessions dropped because not every ticker traded: `none`.

## Per ticker

| Ticker | Sessions | OHLC inconsistent | Zero volume | Max identical closes | Dividends | Splits | |r|>25% | TR vs AdjClose daily diff: median / p99 / max | TR ann. % | Price-only ann. % |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| XLB | 7,041 | 0 | 0 | 3 | 111 | 2025-12-05: 2 | 0 | 1.49e-07 / 1.91e-05 / 3.76e-04 (2000-12-18) | 8.02 | 5.70 |
| XLE | 7,041 | 0 | 0 | 3 | 112 | 2025-12-05: 2 | 0 | 1.56e-07 / 3.21e-05 / 1.49e-03 (2020-03-23) | 8.82 | 6.05 |
| XLF | 7,041 | 0 | 0 | 3 | 111 | 2016-09-19: 1.231 | 0 | 1.52e-07 / 1.82e-05 / 1.23e-03 (2008-09-19) | 5.89 | 3.88 |
| XLI | 7,041 | 0 | 1 | 3 | 110 | - | 0 | 1.54e-07 / 1.70e-05 / 3.37e-04 (2020-03-23) | 9.16 | 7.28 |
| XLK | 7,041 | 0 | 0 | 2 | 85 | 2025-12-05: 2 | 0 | 1.46e-07 / 5.96e-06 / 1.31e-04 (2018-12-21) | 9.95 | 8.78 |
| XLP | 7,041 | 0 | 0 | 3 | 111 | - | 0 | 1.57e-07 / 1.49e-05 / 1.99e-04 (2022-06-21) | 6.91 | 4.44 |
| XLU | 7,041 | 0 | 0 | 2 | 112 | 2025-12-05: 2 | 0 | 1.49e-07 / 3.65e-05 / 5.06e-04 (2020-03-23) | 7.46 | 3.86 |
| XLV | 7,041 | 0 | 0 | 3 | 106 | - | 0 | 1.51e-07 / 7.62e-06 / 2.51e-04 (2020-03-23) | 8.85 | 7.28 |
| XLY | 7,041 | 0 | 0 | 3 | 111 | 2025-12-05: 2 | 0 | 1.50e-07 / 1.04e-05 / 1.07e-04 (2009-03-20) | 9.49 | 8.28 |
| SPY | 7,041 | 0 | 0 | 2 | 113 | - | 0 | 1.53e-07 / 1.47e-05 / 2.52e-04 (2020-03-20) | 8.51 | 6.64 |

## Calendar gaps over 4 calendar days

- 2001-09-10 -> 2001-09-17 (7 days): September 11 attacks
- 2006-12-29 -> 2007-01-03 (5 days): New Year + national day of mourning for President Ford (2007-01-02)
- 2012-10-26 -> 2012-10-31 (5 days): Hurricane Sandy

## Warnings (reported, not repaired)

- XLI: 1 zero-volume sessions

Blocking checks: passed (duplicates, ordering, missing open/close, non-positive prices, negative dividends).
