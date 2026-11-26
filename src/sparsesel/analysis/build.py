"""Regenerate every Phase 0 figure and table (`uv run sparsesel report build`).

Phase 0 analyses are added incrementally as the trace bank and profiling
results become available; each analysis module registers itself here.
"""

from __future__ import annotations

from sparsesel.paths import reports_root

ANALYSES: list[str] = []


def build_all() -> None:
    out_dir = reports_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ANALYSES:
        print("No analyses registered yet. See src/sparsesel/analysis/build.py.")
        return
    for name in ANALYSES:
        print(f"Running analysis: {name}")
