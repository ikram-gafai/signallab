"""SignalLab command-line interface.

    signallab prepare-data [--synthetic] [--overwrite]     raw download (or synthetic fixture) + processed panel
    signallab validate-data                                data-quality report -> results/data_quality/
    signallab build-features                               point-in-time features -> data/features/
    signallab train --stage validation                     hyperparameter selection on 2010-2018 only
    signallab train --stage test [--experiment NAME ...]   locked walk-forward on the untouched test period
    signallab backtest                                     portfolios from saved predictions
    signallab evaluate                                     signal metrics, bootstrap, pre-registered decision
    signallab report                                       figures and tables from saved results only
    signallab verify-results [--refit]                     audit saved results

Global options (before the command): --data-dir, --results-dir, --config, --selection-file.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    REPORTS_DIR,
    RESEARCH_FILE,
    SELECTION_FILE,
    load_research_config,
)

if TYPE_CHECKING:
    from .config import ResearchConfig
    from .pipeline import Study


def _ctx(args: argparse.Namespace) -> tuple[ResearchConfig, Path, Path, Path]:
    cfg = load_research_config(Path(args.config))
    data = Path(args.data_dir)
    return cfg, data / "raw", data / "processed", Path(args.results_dir)


def cmd_prepare_data(args: argparse.Namespace) -> int:
    from .data.acquire import acquire
    from .data.process import process
    from .data.synthetic import write_synthetic_raw

    cfg, raw, processed, _ = _ctx(args)
    d = cfg.section("data")
    if args.synthetic:
        if raw.exists() and any(raw.iterdir()) and not args.overwrite:
            raise SystemExit(f"{raw} is not empty (use --overwrite)")
        write_synthetic_raw(
            raw,
            cfg.tickers,
            start=d["first_common_session_min"],
            end=args.synthetic_end,
            seed=args.seed,
            signal_strength=args.signal_strength,
        )
        print(f"SYNTHETIC fixture written to {raw} (engineering use only)")
    elif not args.skip_download:
        acquire(
            cfg.tickers,
            d["download_start"],
            d["download_end_exclusive"],
            raw,
            overwrite=args.overwrite,
            impersonate=args.yf_impersonate,
        )
        print(f"raw data written to {raw}")
    man = process(raw, processed, cfg.tickers, d["first_common_session_min"])
    print(
        f"processed panel: {man['rows']:,} rows, {man['common_sessions']:,} sessions "
        f"{man['first_session']}..{man['last_session']}, sha256 {man['panel_sha256'][:12]}"
    )
    return 0


def cmd_validate_data(args: argparse.Namespace) -> int:
    from .data.acquire import verify_raw
    from .data.process import load_panel
    from .pipeline import write_json
    from .validation.quality import quality_report, report_markdown

    cfg, raw, processed, results = _ctx(args)
    prov = verify_raw(raw)
    panel = load_panel(processed)
    man = json.loads((processed / "manifest.json").read_text(encoding="utf-8"))
    rep = quality_report(panel, cfg.assets, cfg.market)
    out = results / "data_quality"
    write_json(out / "report.json", rep)
    write_json(out / "raw_provenance.json", prov)
    write_json(out / "processed_manifest.json", man)
    (out / "report.md").write_text(report_markdown(rep, man, prov), encoding="utf-8", newline="\n")
    print(f"{rep['common_sessions']:,} sessions; {len(rep['warnings'])} warnings -> {out / 'report.md'}")
    for w in rep["warnings"]:
        print("  WARNING", w)
    return 0


def cmd_build_features(args: argparse.Namespace) -> int:
    from .config import file_sha256
    from .data.process import load_panel
    from .features.build import FEATURES, build_features, model_inputs
    from .pipeline import write_json

    cfg, _, processed, results = _ctx(args)
    panel = load_panel(processed)
    feats = build_features(panel, cfg.assets, cfg.market)
    x = model_inputs(feats)
    fdir = Path(args.data_dir) / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    feats.to_csv(fdir / "features_raw.csv", lineterminator="\n", float_format="%.12g", date_format="%Y-%m-%d")
    x.to_csv(fdir / "model_inputs.csv", lineterminator="\n", float_format="%.12g", date_format="%Y-%m-%d")
    complete = x.dropna()
    first = complete.index.get_level_values("date").min()
    doc = {
        "features": [f.__dict__ for f in FEATURES],
        "rows": len(x),
        "complete_rows": len(complete),
        "first_complete_date": first.strftime("%Y-%m-%d"),
        "features_raw_sha256": file_sha256(fdir / "features_raw.csv"),
        "model_inputs_sha256": file_sha256(fdir / "model_inputs.csv"),
    }
    write_json(results / "data_quality" / "features_summary.json", doc)
    print(f"{len(complete):,} complete feature rows from {first:%Y-%m-%d} -> {fdir}")
    return 0


def _study(args: argparse.Namespace) -> tuple[ResearchConfig, Study, Path]:
    from .data.process import load_panel
    from .pipeline import Study

    cfg, _, processed, results = _ctx(args)
    return cfg, Study(cfg, load_panel(processed)), results


def cmd_train(args: argparse.Namespace) -> int:
    from .pipeline import load_selection, run_selection, run_test_stage

    cfg, study, results = _study(args)
    sel_file = Path(args.selection_file)
    if args.stage == "validation":
        meta = run_selection(study, results, sel_file)
        for m, hp in meta["selected"].items():
            print(f"selected {m}: {hp}")
        print(f"wrote {sel_file} - commit it before running the test stage")
        return 0
    if args.allow_uncommitted_selection and not study.panel.synthetic:
        raise SystemExit("--allow-uncommitted-selection is only permitted on synthetic fixture data")
    sel = load_selection(cfg, sel_file, require_committed=not args.allow_uncommitted_selection)
    done = run_test_stage(study, results, sel, only=args.experiment)
    for k, v in done.items():
        print(f"test experiment {k}: {v} signal dates")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from .pipeline import run_backtests

    _, study, results = _study(args)
    s = run_backtests(study, results)
    p = s["primary"]
    for name, v in p.items():
        print(
            f"{name:>14}: ann net {100 * v['ann_return_net']:6.2f}%  vol {100 * v['ann_vol']:5.2f}%  "
            f"MDD {100 * v['max_drawdown']:6.2f}%  turnover/yr {v['turnover_per_year']:5.2f}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .pipeline import evaluate, manifest

    cfg, _, _, results = _ctx(args)
    d = evaluate(cfg, results)
    for k, v in d["comparisons"].items():
        ic, r = v["ic_difference"], v["monthly_net_return_difference"]
        print(
            f"{k}: dIC {ic['estimate']:+.4f} [{ic['ci_low']:+.4f}, {ic['ci_high']:+.4f}]  "
            f"dRet/month {100 * r['estimate']:+.3f}% [{100 * r['ci_low']:+.3f}, {100 * r['ci_high']:+.3f}]"
            f"  -> {v['outcome']}"
        )
    manifest(results)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .pipeline import manifest
    from .reporting.figures import make_all_figures
    from .reporting.tables import write_tables

    cfg, _, _, results = _ctx(args)
    out = Path(args.reports_dir)
    figs = make_all_figures(cfg, results, out / "figures")
    tables = write_tables(cfg, results, results / "summary")
    manifest(results)
    print(f"{len(figs)} figures -> {out / 'figures'}; tables -> {tables}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from .evaluation.verify import verify

    cfg, _, processed, results = _ctx(args)
    rep = verify(cfg, results, processed if processed.exists() else None, args.refit, Path(args.selection_file))
    for k, v in rep.items():
        status = v if not isinstance(v, list) else ("OK" if not v else f"{len(v)} problems")
        print(f"{k}: {status}")
        if isinstance(v, list):
            for item in v[:20]:
                print("   ", item)
    print("VERIFIED" if rep["ok"] else "VERIFICATION FAILED")
    return 0 if rep["ok"] else 1


def cmd_clean_results(args: argparse.Namespace) -> int:
    _, _, _, results = _ctx(args)
    if results.resolve() == DEFAULT_RESULTS_DIR.resolve() and not args.yes:
        raise SystemExit("refusing to delete the committed results directory without --yes")
    shutil.rmtree(results, ignore_errors=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="signallab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--reports-dir", default=str(REPORTS_DIR))
    p.add_argument("--config", default=str(RESEARCH_FILE))
    p.add_argument("--selection-file", default=str(SELECTION_FILE))
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("prepare-data")
    s.add_argument("--synthetic", action="store_true", help="write a deterministic synthetic fixture instead")
    s.add_argument("--synthetic-end", default="2026-12-18")
    s.add_argument("--signal-strength", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--skip-download", action="store_true", help="re-process existing raw files only")
    s.add_argument(
        "--yf-impersonate",
        default=None,
        help="curl_cffi browser profile for yfinance's HTTP session (default: yfinance's own)",
    )
    s.set_defaults(func=cmd_prepare_data)
    sub.add_parser("validate-data").set_defaults(func=cmd_validate_data)
    sub.add_parser("build-features").set_defaults(func=cmd_build_features)
    s = sub.add_parser("train")
    s.add_argument("--stage", choices=["validation", "test"], required=True)
    s.add_argument("--experiment", nargs="*", default=None)
    s.add_argument("--allow-uncommitted-selection", action="store_true", help="synthetic fixtures only")
    s.set_defaults(func=cmd_train)
    sub.add_parser("backtest").set_defaults(func=cmd_backtest)
    sub.add_parser("evaluate").set_defaults(func=cmd_evaluate)
    sub.add_parser("report").set_defaults(func=cmd_report)
    s = sub.add_parser("verify-results")
    s.add_argument("--refit", action="store_true", help="also retrain the primary walk-forward")
    s.set_defaults(func=cmd_verify)
    s = sub.add_parser("clean-results")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_clean_results)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
