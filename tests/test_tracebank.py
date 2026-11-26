"""Tests for the trace-bank storage format (§4.5): write/read roundtrip,
manifest append/dedup, and resumability (existing_trace_ids)."""

from __future__ import annotations

import torch

from sparsesel.store.tracebank import (
    append_to_manifest,
    existing_trace_ids,
    load_manifest,
    write_trace,
)


def test_write_and_reload_tensors_roundtrip(tmp_path):
    k = torch.randn(2, 4, 16, 8)
    record = write_trace(
        tmp_path,
        model="test-model",
        dataset="test-ds",
        trace_id="item0",
        tensors={"k": k},
        meta={"prompt_len": 10, "total_len": 16, "correct": True, "finish_reason": "stop"},
    )
    from safetensors.torch import load_file

    reloaded = load_file(tmp_path / record.tensors_path)
    assert torch.allclose(reloaded["k"], k)


def test_manifest_append_and_dedup(tmp_path):
    record1 = write_trace(
        tmp_path, "m", "ds", "t1", {"k": torch.zeros(1)}, {"prompt_len": 1, "total_len": 2}
    )
    append_to_manifest(tmp_path, [record1])

    # re-writing the same trace_id should replace, not duplicate
    record1_updated = write_trace(
        tmp_path, "m", "ds", "t1", {"k": torch.ones(1)}, {"prompt_len": 1, "total_len": 3}
    )
    append_to_manifest(tmp_path, [record1_updated])

    manifest = load_manifest(tmp_path)
    assert len(manifest) == 1
    assert manifest.iloc[0]["total_len"] == 3


def test_existing_trace_ids_supports_resumability(tmp_path):
    for i in range(3):
        record = write_trace(
            tmp_path, "m", "ds", f"t{i}", {"k": torch.zeros(1)}, {"prompt_len": 1, "total_len": 2}
        )
        append_to_manifest(tmp_path, [record])

    ids = existing_trace_ids(tmp_path, "m", "ds")
    assert ids == {"t0", "t1", "t2"}
    assert existing_trace_ids(tmp_path, "m", "other-ds") == set()
