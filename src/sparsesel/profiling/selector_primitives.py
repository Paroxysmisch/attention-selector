"""Selector-primitive microbenchmarks (§4.7, item 4): Hamming-distance scan
with popcount (HashAttention-style), exact q.K scoring, and torch.topk at
large L. Simple torch/Triton implementations, as the brief allows."""

from __future__ import annotations

from typing import Any

import torch

from sparsesel.profiling.bench_utils import time_cuda


def hamming_scan_popcount(num_tokens: int, num_heads: int, code_bits: int = 32) -> dict[str, Any]:
    """Hamming-distance scan: popcount(query_code XOR key_code) over all
    tokens x heads, 32-bit codes (HashAttention-style selector primitive)."""
    dtype = torch.int32
    query_codes = torch.randint(0, 2**31 - 1, (num_heads, 1), dtype=dtype, device="cuda")
    key_codes = torch.randint(0, 2**31 - 1, (num_heads, num_tokens), dtype=dtype, device="cuda")

    def op():
        xor = query_codes ^ key_codes
        # popcount via bit tricks (torch has no native popcount for int32 on all backends)
        x = xor.to(torch.int64) & 0xFFFFFFFF
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F
        popcount = (x * 0x01010101) >> 24
        return popcount

    timing = time_cuda(op)
    return {
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "code_bits": code_bits,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
        "tokens_per_sec": num_tokens * num_heads / (timing.median_ms / 1000),
    }


def exact_qk_scoring(num_tokens: int, num_heads: int, head_dim: int = 128) -> dict[str, Any]:
    """Exact q.K scoring over all L keys, one query per head."""
    q = torch.randn(num_heads, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(num_heads, num_tokens, head_dim, device="cuda", dtype=torch.bfloat16)

    def op():
        torch.bmm(q, k.transpose(1, 2))

    timing = time_cuda(op)
    flops = 2 * num_heads * num_tokens * head_dim
    return {
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
        "gflops_per_sec": flops / (timing.median_ms / 1000) / 1e9,
    }


def topk_benchmark(num_tokens: int, num_heads: int, k: int = 2048) -> dict[str, Any]:
    scores = torch.randn(num_heads, num_tokens, device="cuda", dtype=torch.float32)

    def op():
        torch.topk(scores, k=min(k, num_tokens), dim=-1)

    timing = time_cuda(op)
    return {
        "num_tokens": num_tokens,
        "num_heads": num_heads,
        "k": k,
        "median_ms": timing.median_ms,
        "q1_ms": timing.q1_ms,
        "q3_ms": timing.q3_ms,
    }
