"""Run metadata: every output directory gets a run.json for reproducibility."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for mod_name in ("torch", "transformers", "numpy", "accelerate"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not installed"
    return versions


def hardware_summary() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
    }
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        info["cuda_available"] = "torch not installed"
    return info


def write_run_json(
    out_dir: Path,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write run.json with git SHA, config, package versions, hardware, timings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "git_sha": git_sha(),
        "config": config,
        "package_versions": package_versions(),
        "hardware": hardware_summary(),
        "timestamp_unix": time.time(),
    }
    if extra:
        payload.update(extra)
    out_path = out_dir / "run.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    return out_path
