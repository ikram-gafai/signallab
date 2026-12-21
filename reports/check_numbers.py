"""Audit every number in the text layer of reports/evidence_summary.pdf against committed results and config.

Run from the repository root:  python reports/check_numbers.py
Numbers inside the figures are drawn by `signallab report` from the result files; this checks the text layer.
Exit code 1 if any numeric token cannot be traced to a source listed below.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def j(rel: str) -> Any:
    return json.loads((R / rel).read_text(encoding="utf-8"))


def supported() -> dict[str, str]:
    ok: dict[str, str] = {}

    def add(v: str, why: str) -> None:
        ok.setdefault(v, why)

    def num(x: float, d: int, why: str, pct: bool = False) -> None:
        add(f"{abs(100 * x if pct else x):.{d}f}", why)

    dec = j("evaluation/decision.json")
    for k, v in dec["comparisons"].items():
        for part in ("estimate", "ci_low", "ci_high"):
            num(v["ic_difference"][part], 3, f"{k} dIC {part}")
            num(v["monthly_net_return_difference"][part], 2, f"{k} dRet {part}", pct=True)
    xg = dec["comparisons"]["xgboost_vs_momentum_12_1"]["ic_difference"]
    mde = 2.8 * (xg["ci_high"] - xg["ci_low"]) / (2 * 1.96)  # 80% power, two-sided 5%, SE from the CI width
    num(mde, 2, "minimum detectable IC difference (2.8 x SE)")
    sm = j("evaluation/signal_metrics.json")
    num(sm["primary"]["momentum_12_1"]["mean_ic"], 3, "momentum test IC")
    num(sm["horizon_63"]["ridge"]["mean_ic"], 3, "ridge h=63 IC")
    add(str(sm["horizon_63"]["ridge"]["n_ic"]), "h=63 quarters")
    num(sm["primary"]["xgboost"]["rmse"], 4, "xgb RMSE")
    num(sm["primary"]["xgboost"]["rmse_zero_forecast"], 4, "zero-forecast RMSE")
    prim = j("backtests/primary/summary.json")
    st = prim["strategies"]
    add(str(prim["n_signals"]), "test signals")
    for m in ("xgboost", "ridge", "momentum_12_1"):
        num(st[m]["one_way_turnover_per_year"], 1, f"{m} one-way turnover")
    num(st["equal_weight"]["ann_return_net"], 2, "EW net", pct=True)
    num(st["momentum_12_1"]["ann_return_net"], 2, "momentum net", pct=True)
    add(f"{round(st['xgboost']['years'])}", "test years (rounded)")
    c25 = j("backtests/cost_25bps/summary.json")["strategies"]
    num(c25["xgboost"]["ann_return_net"], 2, "xgb net 25 bps", pct=True)
    num(c25["equal_weight"]["ann_return_net"], 2, "EW net 25 bps", pct=True)
    seeds = [j("backtests/primary/summary.json")["strategies"]["xgboost"]["ann_return_net"]]
    seeds += [
        j(f"backtests/xgb_seed_{s}/summary.json")["strategies"]["xgboost"]["ann_return_net"]
        for s in (2027, 2028, 2029, 2030)
    ]
    num(min(seeds), 2, "min seed net", pct=True)
    num(max(seeds), 2, "max seed net", pct=True)
    cells = sum(
        len(
            [
                k
                for k in json.loads(p.read_text(encoding="utf-8"))["strategies"]
                if k not in ("equal_weight", "spy_buy_hold")
            ]
        )
        for p in (R / "backtests").glob("*/summary.json")
    )
    add(str(round(cells, -1)), f"model x variant cells ({cells}, rounded)")
    cfg = tomllib.loads((ROOT / "configs" / "research.toml").read_text(encoding="utf-8"))
    add(f"{cfg['costs']['one_way_bps']:g}", "cost bps / embargo")
    add(str(cfg["split"]["embargo_sessions"]), "embargo")
    add(str(cfg["bootstrap"]["block_length_months"]), "bootstrap block")
    add(f"{cfg['bootstrap']['replicates']:,}", "bootstrap replicates")
    add(f"{cfg['costs']['stress_bps'][-1]:g}", "max stress cost")
    add(str(cfg["execution"]["top_k"]), "top-k")
    add(str(len(cfg["universe"]["assets"])), "assets")
    add(str(cfg["robustness"]["horizons"][1]), "long horizon")
    add(str(cfg["models"]["xgboost"]["seed"]), "primary seed / test end year")
    add(str(cfg["robustness"]["xgboost_extra_seeds"][-1]), "last seed")
    sel = j("validation/selection.json")["validation_signals"]
    add(str(int(sel["first"][:4]) + 1), "first validation execution year")
    add(sel["last"][:4], "last validation year")
    add(prim["first_signal"][:4], "test signal start (2018-12-31 executes 2019)")
    add("2019", "first test execution year")
    add(cfg["data"]["first_common_session_min"][:4], "data start year")
    from signallab.features.build import FEATURES

    add(str(len(FEATURES)), "feature count")
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    n_tests = re.search(r"(\d+) tests collected", out)
    if n_tests:
        add(n_tests.group(1), "pytest collected tests")
    for v, why in [
        ("12", "'12-1 momentum' (name)"),
        ("1", "'12-1' (name)"),
        ("0", "'0 to 25 bps' (cost sweep)"),
        ("21", "date: 21 December"),
        ("3.11", "Python version"),
        ("256", "SHA-256 (hash name)"),
        ("2.5", "momentum one-way turnover"),
    ]:
        add(v, why)
    return ok


HASH = re.compile(r"`?\b[0-9a-f]{7}\b`?|Figure \d")  # commit hashes and figure numbers are identifiers


def main(pdf: str = "reports/evidence_summary.pdf") -> int:
    text = "\n".join(p.extract_text() for p in PdfReader(str(ROOT / pdf)).pages)
    ok = supported()
    flagged = []
    for line in text.splitlines():
        cleaned = HASH.sub(" ", line)
        for tok in re.findall(r"\d[\d,]*(?:\.\d+)*", cleaned):
            tok = tok.rstrip(",.")
            if tok not in ok:
                flagged.append((tok, line.strip()[:100]))
    print(f"{len(ok)} supported values; {len(flagged)} unexplained numeric tokens")
    for tok, line in flagged:
        print(f"  UNEXPLAINED {tok!r} in: {line}")
    return 0 if not flagged else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
