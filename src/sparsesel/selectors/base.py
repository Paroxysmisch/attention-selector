"""Selector interface (§4.6).

A Selector picks, for each query head at a decode step, which KV-cache
positions to attend to exactly, given a budget. It gets read-only access
to the layer's keys/values (and any per-token metadata it maintains
itself) and returns per-head selected indices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor


@dataclass
class SelectionResult:
    """Indices (batch, num_q_heads, budget) into the kv_len axis selected by
    a selector, plus any extra bytes/token spent on selector metadata."""

    indices: Tensor
    extra_bytes_per_token: float = 0.0


class Selector(ABC):
    """Base class for all selectors. Stateless unless noted otherwise."""

    name: str

    @abstractmethod
    def select(
        self,
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        budget: int,
        query_positions: Tensor,
    ) -> SelectionResult:
        """Select up to `budget` KV positions per (batch, q_head).

        query: (batch, num_q_heads, num_queries, head_dim)
        keys:  (batch, num_kv_heads, kv_len, head_dim)  -- post-RoPE
        values: (batch, num_kv_heads, kv_len, head_dim)
        query_positions: (num_queries,) absolute positions, for causal
            masking (a selector must never select a key position > query
            position).
        """
        raise NotImplementedError

    def on_new_tokens(  # noqa: B027 -- intentional no-op default
        self, keys: Tensor, values: Tensor, positions: Tensor
    ) -> None:
        """Called whenever new keys/values are appended to the cache
        (decode-time growth). Stateful selectors (e.g. page-based ones that
        maintain running min/max bounds) override this; stateless
        selectors can ignore it."""
