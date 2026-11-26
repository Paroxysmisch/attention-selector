"""Dense vs. sparse decode attention for one layer (§4.7, item 3): dense
SDPA attention vs. attention over k gathered tokens, with KV in GPU
memory vs. CPU memory (pinned, copied just-in-time)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from sparsesel.profiling.bench_utils import time_cuda


def dense_decode_attention(
    kv_len: int, num_q_heads: int = 32, num_kv_heads: int = 8, head_dim: int = 128
) -> dict[str, Any]:
    """One decode step of dense attention: 1 query, kv_len keys/values, GPU-resident."""
    q = torch.randn(1, num_q_heads, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, num_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, num_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.bfloat16)

    def op():
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    timing = time_cuda(op)
    return {
        "mode": "dense_gpu_resident",
        "kv_len": kv_len,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
    }


def sparse_decode_attention_gpu_kv(
    kv_len: int,
    k_selected: int,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
) -> dict[str, Any]:
    """Decode attention over k_selected gathered tokens, KV resident on
    GPU (gather is a GPU-local index_select, no host transfer)."""
    q = torch.randn(1, num_q_heads, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    k_full = torch.randn(1, num_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.bfloat16)
    v_full = torch.randn(1, num_kv_heads, kv_len, head_dim, device="cuda", dtype=torch.bfloat16)
    idx = torch.randperm(kv_len, device="cuda")[:k_selected]

    def op():
        k_sel = k_full.index_select(2, idx)
        v_sel = v_full.index_select(2, idx)
        F.scaled_dot_product_attention(q, k_sel, v_sel, enable_gqa=True)

    timing = time_cuda(op)
    return {
        "mode": "sparse_gpu_resident",
        "kv_len": kv_len,
        "k_selected": k_selected,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
    }


def sparse_decode_attention_cpu_kv(
    kv_len: int,
    k_selected: int,
    num_q_heads: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
) -> dict[str, Any]:
    """Decode attention over k_selected gathered tokens, KV resident on
    pinned CPU memory: CPU-side gather + pinned-to-GPU copy + attention."""
    q = torch.randn(1, num_q_heads, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    k_cpu = torch.randn(num_kv_heads, kv_len, head_dim, dtype=torch.bfloat16, pin_memory=False)
    v_cpu = torch.randn(num_kv_heads, kv_len, head_dim, dtype=torch.bfloat16, pin_memory=False)
    idx = torch.randperm(kv_len)[:k_selected]

    k_pinned = torch.empty(
        num_kv_heads, k_selected, head_dim, dtype=torch.bfloat16, pin_memory=True
    )
    v_pinned = torch.empty(
        num_kv_heads, k_selected, head_dim, dtype=torch.bfloat16, pin_memory=True
    )

    def op():
        torch.index_select(k_cpu, 1, idx, out=k_pinned)
        torch.index_select(v_cpu, 1, idx, out=v_pinned)
        k_gpu = k_pinned.to("cuda", non_blocking=True).unsqueeze(0)
        v_gpu = v_pinned.to("cuda", non_blocking=True).unsqueeze(0)
        F.scaled_dot_product_attention(q, k_gpu, v_gpu, enable_gqa=True)

    timing = time_cuda(op)
    return {
        "mode": "sparse_cpu_resident",
        "kv_len": kv_len,
        "k_selected": k_selected,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
    }
