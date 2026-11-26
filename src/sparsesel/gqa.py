"""Shared grouped-query-attention (GQA) head-mapping helper."""

from __future__ import annotations

from torch import Tensor


def expand_kv_heads(x: Tensor, num_q_heads: int) -> Tensor:
    """Repeat KV heads to align with Q heads: q head `h` reads kv head
    `h // (num_q_heads // num_kv_heads)`."""
    num_kv_heads = x.shape[1]
    if num_kv_heads == num_q_heads:
        return x
    group_size = num_q_heads // num_kv_heads
    return x.repeat_interleave(group_size, dim=1)
