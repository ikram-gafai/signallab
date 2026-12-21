"""Audit committed results: hashes, then independent recomputation from the saved artefacts.

Levels:
  1. every file listed in results/manifest.json has the recorded SHA-256 (and none is missing);
  2. evaluation outputs (signal metrics, bootstrap, decision) are regenerated from the saved predictions and
     backtest files and must be byte-identical;
  3. if the processed panel is available and matches the recorded hash: backtests are regenerated from the
     saved predictions and must be byte-identical;
  4. optional ``refit``: the primary walk-forward is re-trained and its predictions must be byte-identical
     (same platform/library versions; a different BLAS or CPU may change the last digits).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import ResearchConfig, file_sha256


def _compare_trees(a: Path, b: Path, sub: str, skip: Callable[[str], bool] = lambda _: False) -> list[str]:
    bad = []
    fa = {p.relative_to(a / sub).as_posix() for p in (a / sub).rglob("*") if p.is_file()}
    fb = {p.relative_to(b / sub).as_posix() for p in (b / sub).rglob("*") if p.is_file()}
    for rel in sorted(fa | fb):
        if skip(rel):
            continue
        if rel not in fa or rel not in fb:
            bad.append(f"{sub}/{rel}: present in only one tree")
        elif file_sha256(a / sub / rel) != file_sha256(b / sub / rel):
            bad.append(f"{sub}/{rel}: differs after recomputation")
    return bad


def check_manifest(results_dir: Path) -> list[str]:
    man = json.loads((results_dir / "manifest.json").read_text(encoding="utf-8"))["files"]
    bad = []
    for rel, h in man.items():
        p = results_dir / rel
        if not p.exists():
            bad.append(f"missing: {rel}")
        elif file_sha256(p) != h:
            bad.append(f"hash mismatch: {rel}")
    extra = (
        {p.relative_to(results_dir).as_posix() for p in results_dir.rglob("*") if p.is_file()}
        - set(man)
        - {"manifest.json"}
    )
    bad += [f"not in manifest: {e}" for e in sorted(extra)]
    return bad


def verify(
    cfg: ResearchConfig, results_dir: Path, processed_dir: Path | None, refit: bool, selection_file: Path | None = None
) -> dict[str, Any]:
    from ..data.process import load_panel
    from ..pipeline import Study, evaluate, load_selection, run_backtests, run_test_stage
    from ..reporting.tables import write_tables

    report: dict[str, Any] = {"manifest": check_manifest(results_dir)}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "results"
        shutil.copytree(results_dir / "test", tmp / "test")
        shutil.copytree(results_dir / "backtests", tmp / "backtests")
        evaluate(cfg, tmp)
        report["evaluation_recomputed"] = _compare_trees(results_dir, tmp, "evaluation")
        if (results_dir / "summary").exists():
            shutil.copytree(results_dir / "validation", tmp / "validation")
            write_tables(cfg, tmp, tmp / "summary")
            report["summary_tables_recomputed"] = _compare_trees(results_dir, tmp, "summary")
        dq = results_dir / "data_quality" / "processed_manifest.json"
        panel_ok = False
        if processed_dir is not None and (processed_dir / "manifest.json").exists() and dq.exists():
            want = json.loads(dq.read_text(encoding="utf-8"))["panel_sha256"]
            got = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))["panel_sha256"]
            panel_ok = want == got and file_sha256(processed_dir / "panel.csv") == want
            report["panel_matches_recorded_hash"] = panel_ok
        if panel_ok and processed_dir is not None:
            study = Study(cfg, load_panel(processed_dir))
            shutil.rmtree(tmp / "backtests")
            run_backtests(study, tmp)
            report["backtests_recomputed"] = _compare_trees(results_dir, tmp, "backtests")
            if refit:
                if selection_file is None:
                    raise ValueError("refit needs the selection file")
                sel = load_selection(cfg, selection_file, require_committed=False)
                ref = Path(td) / "refit"
                run_test_stage(study, ref, sel, only=["primary"])
                bad = []
                for p in sorted((results_dir / "test" / "primary" / "predictions").glob("*.csv")):
                    q = ref / "test" / "primary" / "predictions" / p.name
                    if not q.exists() or file_sha256(p) != file_sha256(q):
                        bad.append(f"refit predictions differ: {p.name}")
                report["refit_primary"] = bad
        else:
            report["backtests_recomputed"] = "skipped: processed panel unavailable or hash differs (re-download?)"
    report["ok"] = all(not v for k, v in report.items() if isinstance(v, list))
    return report
