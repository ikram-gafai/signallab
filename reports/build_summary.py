"""Build the one-page evidence summary: Typst -> PDF (+ PNG preview) -> page/size/metadata checks.

Run from the repository root with the `paper` extra installed (pip install typst==0.15.2 pypdf==7.1.1):
    python reports/build_summary.py
Figures must already exist (`signallab report`). Outputs: reports/evidence_summary.pdf (committed) and
reports/evidence_summary_preview.png (local, git-ignored).
"""

from __future__ import annotations

import sys
from pathlib import Path

import typst
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
SRC, PDF, PNG = HERE / "evidence_summary.typ", HERE / "evidence_summary.pdf", HERE / "evidence_summary_preview.png"
A4 = (595.2756, 841.8898)  # points


def main() -> int:
    typst.compile(str(SRC), output=str(PDF), root=str(HERE))
    reader = PdfReader(str(PDF))
    n_pages = len(reader.pages)
    typst.compile(str(SRC), output=str(PNG), format="png", ppi=200, root=str(HERE))
    box = reader.pages[0].mediabox
    a4 = abs(float(box.width) - A4[0]) < 0.5 and abs(float(box.height) - A4[1]) < 0.5
    meta = reader.metadata or {}
    size_mb = PDF.stat().st_size / 1e6
    print(f"pages={n_pages} a4={a4} size={size_mb:.3f} MB author={meta.get('/Author')!r}")
    ok = n_pages == 1 and a4 and size_mb < 5 and meta.get("/Author") == "Ikram Gafai"
    print("CHECKS PASSED" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
