"""Non-blocking data-quality checks and the data-quality report.

Blocking problems (duplicates, non-positive prices, missing open/close) are raised in ``data.process``.
Everything here is *reported* and left unchanged, so the analysis never depends on silent repairs.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from ..data.process import Panel

# NYSE full-day closures longer than a normal weekend gap (calendar days between sessions > 4).
KNOWN_CLOSURES = {
    ("2001-09-10", "2001-09-17"): "September 11 attacks",
    ("2006-12-29", "2007-01-03"): "New Year + national day of mourning for President Ford (2007-01-02)",
    ("2012-10-26", "2012-10-31"): "Hurricane Sandy",
}
STALE_RUN = 5
EXTREME_ABS_RETURN = 0.25


def _runs_of_equal(values: np.ndarray) -> int:
    """Length of the longest run of identical consecutive values."""
    if len(values) == 0:
        return 0
    best = cur = 1
    for a, b in itertools.pairwise(values):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def calendar_gaps(calendar: pd.DatetimeIndex) -> list[dict[str, Any]]:
    out = []
    d = calendar.to_series().diff().dt.days
    for end, gap in d[d > 4].items():
        start = calendar[calendar.get_loc(end) - 1]
        key = (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        out.append({"from": key[0], "to": key[1], "calendar_days": int(gap), "known": KNOWN_CLOSURES.get(key)})
    return out


def quality_report(panel: Panel, assets: list[str], market: str) -> dict[str, Any]:
    tickers = [*assets, market]
    o, h, lo, c = (panel[f][tickers] for f in ("open", "high", "low", "close"))
    vol, adj, div, spl = (panel[f][tickers] for f in ("volume", "adj_close", "dividends", "stock_splits"))
    trc = panel["tr_close"][tickers]
    per: dict[str, Any] = {}
    for t in tickers:
        r = trc[t].pct_change().iloc[1:]
        adj_r = adj[t].pct_change().iloc[1:]
        diff = (r - adj_r).abs()
        ohlc_bad = (h[t] < np.maximum(o[t], c[t]) - 1e-9) | (lo[t] > np.minimum(o[t], c[t]) + 1e-9)
        extreme = r[r.abs() > EXTREME_ABS_RETURN]
        per[t] = {
            "sessions": int(c[t].notna().sum()),
            "first": panel.calendar[0].strftime("%Y-%m-%d"),
            "last": panel.calendar[-1].strftime("%Y-%m-%d"),
            "missing_values": int(panel["close"][t].isna().sum() + panel["open"][t].isna().sum()),
            "ohlc_inconsistent_sessions": int(ohlc_bad.sum()),
            "ohlc_inconsistent_examples": [d.strftime("%Y-%m-%d") for d in ohlc_bad[ohlc_bad].index[:5]],
            "zero_volume_sessions": int((vol[t] == 0).sum()),
            "longest_identical_close_run": _runs_of_equal(c[t].to_numpy()),
            "extreme_return_sessions": {d.strftime("%Y-%m-%d"): round(float(v), 6) for d, v in extreme.items()},
            "dividend_events": int((div[t] > 0).sum()),
            "split_events": {d.strftime("%Y-%m-%d"): float(v) for d, v in spl[t][spl[t] > 0].items()},
            "tr_vs_adjclose_abs_return_diff": {
                "median": float(diff.median()),
                "p99": float(diff.quantile(0.99)),
                "max": float(diff.max()),
                "max_date": diff.idxmax().strftime("%Y-%m-%d") if len(diff) else None,
                "sessions_over_1bp": int((diff > 1e-4).sum()),
            },
            "total_return_close_ann_pct": float(
                100 * ((trc[t].iloc[-1] / trc[t].iloc[0]) ** (252 / (len(trc) - 1)) - 1)
            ),
            "price_only_close_ann_pct": float(100 * ((c[t].iloc[-1] / c[t].iloc[0]) ** (252 / (len(c) - 1)) - 1)),
        }
    gaps = calendar_gaps(panel.calendar)
    warnings = []
    for t, v in per.items():
        if v["ohlc_inconsistent_sessions"]:
            warnings.append(f"{t}: {v['ohlc_inconsistent_sessions']} sessions with High/Low outside Open/Close")
        if v["zero_volume_sessions"]:
            warnings.append(f"{t}: {v['zero_volume_sessions']} zero-volume sessions")
        if v["longest_identical_close_run"] >= STALE_RUN:
            warnings.append(f"{t}: {v['longest_identical_close_run']} identical consecutive closes")
        if v["extreme_return_sessions"]:
            warnings.append(f"{t}: {len(v['extreme_return_sessions'])} daily returns beyond +/-25%")
    for g in gaps:
        if g["known"] is None:
            warnings.append(f"unexplained calendar gap {g['from']} -> {g['to']} ({g['calendar_days']} days)")
    return {
        "synthetic": panel.synthetic,
        "common_sessions": len(panel.calendar),
        "first_session": panel.calendar[0].strftime("%Y-%m-%d"),
        "last_session": panel.calendar[-1].strftime("%Y-%m-%d"),
        "calendar_gaps_over_4_days": gaps,
        "per_ticker": per,
        "warnings": warnings,
        "blocking_checks": "passed (duplicates, ordering, missing open/close, non-positive prices, negative dividends)",
    }


def report_markdown(rep: dict[str, Any], manifest: dict[str, Any], provenance: dict[str, Any]) -> str:
    lines = ["# Data-quality report", ""]
    if rep["synthetic"]:
        lines += ["> **SYNTHETIC FIXTURE DATA - not market data.**", ""]
    lines += [
        f"Source: {provenance.get('source')} (library {provenance.get('library')} "
        f"{provenance.get('library_version')}), collected {provenance.get('collected_at_utc')}.",
        f"Request: `{provenance.get('request')}`.",
        "",
        f"Common sessions: **{rep['common_sessions']:,}** ({rep['first_session']} to {rep['last_session']}). "
        f"Processed panel SHA-256 `{manifest['panel_sha256']}`.",
        "",
        f"Sessions dropped because not every ticker traded: `{manifest['dropped_non_common_sessions'] or 'none'}`.",
        "",
        "## Per ticker",
        "",
        "| Ticker | Sessions | OHLC inconsistent | Zero volume | Max identical closes | Dividends | Splits | "
        "|r|>25% | TR vs AdjClose daily diff: median / p99 / max | TR ann. % | Price-only ann. % |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for t, v in rep["per_ticker"].items():
        d = v["tr_vs_adjclose_abs_return_diff"]
        lines.append(
            f"| {t} | {v['sessions']:,} | {v['ohlc_inconsistent_sessions']} | {v['zero_volume_sessions']} | "
            f"{v['longest_identical_close_run']} | {v['dividend_events']} | "
            f"{', '.join(f'{k}: {s:g}' for k, s in v['split_events'].items()) or '-'} | "
            f"{len(v['extreme_return_sessions'])} | {d['median']:.2e} / {d['p99']:.2e} / {d['max']:.2e} "
            f"({d['max_date']}) | {v['total_return_close_ann_pct']:.2f} | {v['price_only_close_ann_pct']:.2f} |"
        )
    lines += ["", "## Calendar gaps over 4 calendar days", ""]
    for g in rep["calendar_gaps_over_4_days"]:
        lines.append(f"- {g['from']} -> {g['to']} ({g['calendar_days']} days): {g['known'] or 'UNEXPLAINED'}")
    if not rep["calendar_gaps_over_4_days"]:
        lines.append("- none")
    lines += ["", "## Warnings (reported, not repaired)", ""]
    lines += [f"- {w}" for w in rep["warnings"]] or ["- none"]
    lines += ["", f"Blocking checks: {rep['blocking_checks']}.", ""]
    return "\n".join(lines)
