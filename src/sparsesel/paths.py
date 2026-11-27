"""Central path resolution. No hard-coded paths elsewhere in the codebase."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Root directory for all generated data (traces, caches, profiling outputs).

    Controlled by $SPARSESEL_DATA, default ./data (gitignored).
    """
    raw = os.environ.get("SPARSESEL_DATA", str(REPO_ROOT / "data"))
    p = Path(raw).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def configs_root() -> Path:
    return REPO_ROOT / "configs"


def reports_root() -> Path:
    return REPO_ROOT / "reports" / "phase0"


def phase1_reports_root() -> Path:
    return REPO_ROOT / "reports" / "phase1"
