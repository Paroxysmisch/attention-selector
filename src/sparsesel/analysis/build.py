"""Regenerate every Phase 0 figure and table (`uv run sparsesel report build`).

Phase 0 analyses are added incrementally as the trace bank and profiling
results become available; each analysis module registers itself here.
"""

from __future__ import annotations

from sparsesel.paths import data_root, reports_root

ANALYSES: list[str] = ["first_look"]


def build_all() -> None:
    out_dir = reports_root()
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("Running analysis: first_look")
    from sparsesel.analysis.first_look import run_first_look

    results = run_first_look(data_root(), figures_dir, tables_dir)
    print(results)
