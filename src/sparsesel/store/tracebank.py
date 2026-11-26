"""Trace-bank storage format (§4.5): chunked, memory-mappable per-trace
tensor files (safetensors -- the brief's explicit zarr-or-safetensors
alternative) plus a Parquet manifest listing every trace.

Layout:
    <data_root>/traces/<model>/<dataset>/<trace_id>/
        tensors.safetensors   -- k, v (full seq, sampled layers),
                                   q, residual (sampled positions only)
        meta.json              -- token ids, text, phase boundaries,
                                   finish reason, correctness
    <data_root>/traces/manifest.parquet
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from safetensors.torch import save_file


@dataclass
class TraceRecord:
    trace_id: str
    model: str
    dataset: str
    prompt_len: int
    total_len: int
    correct: bool | None
    finish_reason: str
    phase_boundaries: dict[str, int] = field(default_factory=dict)
    tensors_path: str = ""
    meta_path: str = ""


def write_trace(
    data_root: Path,
    model: str,
    dataset: str,
    trace_id: str,
    tensors: dict[str, torch.Tensor],
    meta: dict[str, Any],
) -> TraceRecord:
    trace_dir = data_root / "traces" / model / dataset / trace_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    tensors_path = trace_dir / "tensors.safetensors"
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tensors_path))

    meta_path = trace_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str))

    return TraceRecord(
        trace_id=trace_id,
        model=model,
        dataset=dataset,
        prompt_len=meta["prompt_len"],
        total_len=meta["total_len"],
        correct=meta.get("correct"),
        finish_reason=meta.get("finish_reason", "unknown"),
        phase_boundaries=meta.get("phase_boundaries", {}),
        tensors_path=str(tensors_path.relative_to(data_root)),
        meta_path=str(meta_path.relative_to(data_root)),
    )


def append_to_manifest(data_root: Path, records: list[TraceRecord]) -> Path:
    manifest_path = data_root / "traces" / "manifest.parquet"
    rows = [
        {
            "trace_id": r.trace_id,
            "model": r.model,
            "dataset": r.dataset,
            "prompt_len": r.prompt_len,
            "total_len": r.total_len,
            "correct": r.correct,
            "finish_reason": r.finish_reason,
            "phase_boundaries": json.dumps(r.phase_boundaries),
            "tensors_path": r.tensors_path,
            "meta_path": r.meta_path,
        }
        for r in records
    ]
    new_df = pd.DataFrame(rows)
    if manifest_path.exists():
        existing = pd.read_parquet(manifest_path)
        existing = existing[~existing["trace_id"].isin(new_df["trace_id"])]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(manifest_path, index=False)
    return manifest_path


def load_manifest(data_root: Path) -> pd.DataFrame:
    manifest_path = data_root / "traces" / "manifest.parquet"
    if not manifest_path.exists():
        return pd.DataFrame(
            columns=[  # type: ignore[arg-type]
                "trace_id",
                "model",
                "dataset",
                "prompt_len",
                "total_len",
                "correct",
                "finish_reason",
                "phase_boundaries",
                "tensors_path",
                "meta_path",
            ]  # fmt: skip
        )
    return pd.read_parquet(manifest_path)


def existing_trace_ids(data_root: Path, model: str, dataset: str) -> set[str]:
    """For resumable jobs: trace IDs already in the manifest for this
    (model, dataset), so a re-run skips items already captured."""
    manifest = load_manifest(data_root)
    subset = manifest[(manifest["model"] == model) & (manifest["dataset"] == dataset)]
    return set(subset["trace_id"])
