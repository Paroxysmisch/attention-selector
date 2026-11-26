"""Bandwidth microbenchmarks (§4.7, item 1): GPU HBM read bandwidth,
host<->device copies from pinned vs pageable memory, and scattered KV-page
gather from CPU memory."""

from __future__ import annotations

from typing import Any

import torch

from sparsesel.profiling.bench_utils import time_cuda


def hbm_read_bandwidth(size_mb: int = 1024) -> dict[str, Any]:
    """GPU memory read bandwidth: time a large elementwise reduction that is
    read-bound (sum of a big tensor already resident on GPU)."""
    n_elements = (size_mb * 1024 * 1024) // 4  # fp32
    x = torch.randn(n_elements, device="cuda", dtype=torch.float32)

    def op():
        x.sum()

    timing = time_cuda(op)
    bytes_read = n_elements * 4
    gbps = bytes_read / (timing.median_ms / 1000) / 1024**3
    return {
        "size_mb": size_mb,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
        "achieved_gbps": gbps,
    }


def h2d_copy_bandwidth(size_mb: int = 256) -> dict[str, Any]:
    """Host-to-device copy bandwidth from pinned vs pageable CPU memory."""
    n_elements = (size_mb * 1024 * 1024) // 4
    results = {}
    for pinned in (False, True):
        cpu_tensor = torch.randn(n_elements, dtype=torch.float32, pin_memory=pinned)
        gpu_tensor = torch.empty(n_elements, dtype=torch.float32, device="cuda")

        def op(src=cpu_tensor, dst=gpu_tensor, non_blocking=pinned):
            dst.copy_(src, non_blocking=non_blocking)

        timing = time_cuda(op)
        bytes_moved = n_elements * 4
        gbps = bytes_moved / (timing.median_ms / 1000) / 1024**3
        results["pinned" if pinned else "pageable"] = {
            "median_ms": timing.median_ms,
            "q1_ms": timing.q1_ms,
            "q3_ms": timing.q3_ms,
            "achieved_gbps": gbps,
        }
    return {"size_mb": size_mb, **results}


def scattered_kv_gather_cpu_side(
    num_tokens: int,
    page_size: int,
    frac_selected: float,
    head_dim: int = 128,
    num_heads: int = 8,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Method (a): CPU-side gather of scattered KV pages, then a pinned copy
    to GPU. Simulates reading a sparse selection of pages from CPU-resident
    KV cache."""
    num_pages = num_tokens // page_size
    num_selected_pages = max(1, int(num_pages * frac_selected))

    kv_cpu = torch.randn(num_pages, page_size, num_heads, head_dim, dtype=dtype, pin_memory=False)
    page_idx = torch.randperm(num_pages)[:num_selected_pages]

    pinned_buffer = torch.empty(
        num_selected_pages, page_size, num_heads, head_dim, dtype=dtype, pin_memory=True
    )
    gpu_buffer = torch.empty(
        num_selected_pages, page_size, num_heads, head_dim, dtype=dtype, device="cuda"
    )

    def op():
        torch.index_select(kv_cpu, 0, page_idx, out=pinned_buffer)
        gpu_buffer.copy_(pinned_buffer, non_blocking=True)

    timing = time_cuda(op)
    bytes_moved = num_selected_pages * page_size * num_heads * head_dim * kv_cpu.element_size()
    gbps = bytes_moved / (timing.median_ms / 1000) / 1024**3
    return {
        "method": "cpu_gather_then_pinned_copy",
        "num_tokens": num_tokens,
        "page_size": page_size,
        "frac_selected": frac_selected,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
        "achieved_gbps": gbps,
    }
