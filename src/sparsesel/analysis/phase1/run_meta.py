"""run.json helper (§3 of the brief): every Phase 1 run directory gets
one, recording the git SHA, config, package versions, hardware, and
timings, so results are reproducible and auditable after the fact."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001 -- run.json should never block on git being unavailable
        return "unknown"


def _versions() -> dict[str, str]:
    versions = {}
    for mod_name in ("torch", "transformers", "pandas", "numpy"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not installed"
    return versions


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    except ImportError:
        pass
    return info


class RunTimer:
    """Context manager recording wall-clock time under a named stage."""

    def __init__(self) -> None:
        self.stages: dict[str, float] = {}

    def stage(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self._start = time.perf_counter()
                return self

            def __exit__(self, *exc):
                timer.stages[name] = time.perf_counter() - self._start
                return False

        return _Ctx()


def write_run_json(run_dir: Path, config: dict[str, Any], timer: RunTimer) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "git_sha": _git_sha(),
        "config": config,
        "versions": _versions(),
        "hardware": _hardware(),
        "timings_s": timer.stages,
        "wall_clock_unix": time.time(),
    }
    out_path = run_dir / "run.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    return out_path
