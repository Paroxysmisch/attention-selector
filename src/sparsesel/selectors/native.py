"""Native selector implementations (§4.6): oracle top-k/top-p, sink+local
(StreamingLLM), random, and Quest.

Fairness defaults (128 sink + 128 local tokens) are applied by the offline
replay engine, not baked into each selector, so every selector can be
compared on equal footing (see src/sparsesel/metrics/replay.py).
"""

from __future__ import annotations

import torch
from torch import Tensor

from sparsesel.gqa import expand_kv_heads
from sparsesel.selectors.base import SelectionResult, Selector


def _causal_scores(query: Tensor, keys: Tensor, query_positions: Tensor) -> Tensor:
    """(batch, num_q_heads, num_queries, kv_len) raw dot-product scores,
    with -inf on non-causal (future) positions."""
    num_q_heads = query.shape[1]
    k_exp = expand_kv_heads(keys, num_q_heads).float()
    q_f = query.float()
    kv_len = k_exp.shape[2]
    scale = 1.0 / (q_f.shape[-1] ** 0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_f, k_exp) * scale

    key_idx = torch.arange(kv_len, device=query.device).view(1, 1, 1, kv_len)
    query_pos = query_positions.view(1, 1, -1, 1).to(query.device)
    mask = key_idx > query_pos
    return scores.masked_fill(mask, float("-inf"))


def _topk_indices_per_row(scores: Tensor, budget: int) -> Tensor:
    """Top-`budget` indices along the last axis, -1-padded where fewer than
    `budget` positions are causally visible."""
    kv_len = scores.shape[-1]
    k = min(budget, kv_len)
    _, idx = torch.topk(scores, k=k, dim=-1)
    # mask out indices that landed on -inf (non-causal) positions
    gathered = torch.gather(scores, -1, idx)
    idx = torch.where(gathered.isinf() & (gathered < 0), torch.full_like(idx, -1), idx)
    if k < budget:
        pad = torch.full((*scores.shape[:-1], budget - k), -1, dtype=idx.dtype, device=idx.device)
        idx = torch.cat([idx, pad], dim=-1)
    return idx


class OracleTopK(Selector):
    """Exact top-k by true attention score (q . k)."""

    name = "oracle_topk"

    def select(
        self, query: Tensor, keys: Tensor, values: Tensor, budget: int, query_positions: Tensor
    ) -> SelectionResult:
        scores = _causal_scores(query, keys, query_positions)
        idx = _topk_indices_per_row(scores, budget)
        return SelectionResult(indices=idx)


class OracleTopP(Selector):
    """Smallest set of tokens (by descending score) whose softmax mass
    reaches `p`, capped at `budget`."""

    name = "oracle_topp"

    def __init__(self, p: float = 0.9) -> None:
        self.p = p

    def select(
        self, query: Tensor, keys: Tensor, values: Tensor, budget: int, query_positions: Tensor
    ) -> SelectionResult:
        scores = _causal_scores(query, keys, query_positions)
        weights = torch.softmax(scores, dim=-1)
        sorted_w, sorted_idx = torch.sort(weights, dim=-1, descending=True)
        cum = torch.cumsum(sorted_w, dim=-1)
        kv_len = scores.shape[-1]

        reached = cum >= self.p
        counts = torch.argmax(reached.int(), dim=-1) + 1
        never = ~reached.any(dim=-1)
        counts = torch.where(never, torch.full_like(counts, kv_len), counts)
        counts = counts.clamp(max=budget)

        max_count = int(counts.max().item())
        idx = sorted_idx[..., :max_count].clone()
        arange = torch.arange(max_count, device=scores.device).view(1, 1, 1, -1)
        pad_mask = arange >= counts.unsqueeze(-1)
        idx = torch.where(pad_mask, torch.full_like(idx, -1), idx)
        if max_count < budget:
            pad = torch.full(
                (*scores.shape[:-1], budget - max_count), -1, dtype=idx.dtype, device=idx.device
            )
            idx = torch.cat([idx, pad], dim=-1)
        return SelectionResult(indices=idx)


class SinkLocal(Selector):
    """StreamingLLM: fixed sink tokens + a sliding local window."""

    name = "sink_local"

    def __init__(self, num_sink: int = 128, window: int = 512) -> None:
        self.num_sink = num_sink
        self.window = window

    def select(
        self, query: Tensor, keys: Tensor, values: Tensor, budget: int, query_positions: Tensor
    ) -> SelectionResult:
        batch, num_q_heads = query.shape[0], query.shape[1]
        num_queries = query_positions.shape[0]
        kv_len = keys.shape[2]
        device = query.device

        all_idx = []
        for qi in range(num_queries):
            pos = int(query_positions[qi].item())
            sink_n = min(self.num_sink, pos + 1)
            local_start = max(sink_n, pos + 1 - self.window)
            local_idx = torch.arange(local_start, pos + 1, device=device)
            sink_idx = torch.arange(0, sink_n, device=device)
            combined = torch.cat([sink_idx, local_idx])
            combined = combined[:budget]
            if combined.numel() < budget:
                pad = torch.full((budget - combined.numel(),), -1, dtype=torch.long, device=device)
                combined = torch.cat([combined, pad])
            all_idx.append(combined)
        idx = torch.stack(all_idx).view(1, 1, num_queries, budget)
        idx = idx.expand(batch, num_q_heads, num_queries, budget).clone()
        _ = kv_len
        return SelectionResult(indices=idx)


class RandomSelector(Selector):
    """Uniform random sampling over causally-visible positions (baseline)."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.generator = torch.Generator().manual_seed(seed)

    def select(
        self, query: Tensor, keys: Tensor, values: Tensor, budget: int, query_positions: Tensor
    ) -> SelectionResult:
        batch, num_q_heads = query.shape[0], query.shape[1]
        num_queries = query_positions.shape[0]
        device = query.device

        all_idx = []
        for qi in range(num_queries):
            pos = int(query_positions[qi].item())
            n_visible = pos + 1
            k = min(budget, n_visible)
            perm = torch.randperm(n_visible, generator=self.generator)[:k].to(device)
            if k < budget:
                pad = torch.full((budget - k,), -1, dtype=torch.long, device=device)
                perm = torch.cat([perm, pad])
            all_idx.append(perm)
        idx = torch.stack(all_idx).view(1, 1, num_queries, budget)
        idx = idx.expand(batch, num_q_heads, num_queries, budget).clone()
        return SelectionResult(indices=idx)


class Quest(Selector):
    """Quest: page-level min/max key bounds give an upper bound on each
    page's max attention score; select the top-scoring pages until the
    budget (in tokens) is met. Reference: Tang et al., "Quest: Query-Aware
    Sparsity for Efficient Long-Context LLM Inference", 2024."""

    name = "quest"

    def __init__(self, page_size: int = 16) -> None:
        self.page_size = page_size

    def _page_bounds(self, keys: Tensor) -> tuple[Tensor, Tensor]:
        """(batch, num_kv_heads, num_pages, head_dim) elementwise min/max
        of keys within each page."""
        batch, num_kv_heads, kv_len, head_dim = keys.shape
        num_pages = (kv_len + self.page_size - 1) // self.page_size
        pad_len = num_pages * self.page_size - kv_len
        if pad_len > 0:
            pad_min = keys.new_full((batch, num_kv_heads, pad_len, head_dim), float("inf"))
            pad_max = keys.new_full((batch, num_kv_heads, pad_len, head_dim), float("-inf"))
            keys_min = torch.cat([keys, pad_min], dim=2)
            keys_max = torch.cat([keys, pad_max], dim=2)
        else:
            keys_min = keys_max = keys
        keys_min = keys_min.view(batch, num_kv_heads, num_pages, self.page_size, head_dim)
        keys_max = keys_max.view(batch, num_kv_heads, num_pages, self.page_size, head_dim)
        return keys_min.min(dim=3).values, keys_max.max(dim=3).values

    def select(
        self, query: Tensor, keys: Tensor, values: Tensor, budget: int, query_positions: Tensor
    ) -> SelectionResult:
        num_q_heads = query.shape[1]
        kmin, kmax = self._page_bounds(keys)
        kmin = expand_kv_heads(kmin, num_q_heads).float()
        kmax = expand_kv_heads(kmax, num_q_heads).float()
        q_f = query.float()
        scale = 1.0 / (q_f.shape[-1] ** 0.5)

        # per-page score upper bound: sum over dims of max(q*kmin, q*kmax)
        q_pos = q_f.clamp_min(0)
        q_neg = q_f.clamp_max(0)
        # (batch, heads, num_queries, num_pages, head_dim)
        ub_per_dim = q_pos.unsqueeze(3) * kmax.unsqueeze(2) + q_neg.unsqueeze(3) * kmin.unsqueeze(2)
        page_ub = ub_per_dim.sum(dim=-1) * scale  # (batch, heads, num_queries, num_pages)

        num_pages = page_ub.shape[-1]
        kv_len = keys.shape[2]
        page_start = torch.arange(num_pages, device=query.device) * self.page_size
        query_pos = query_positions.view(1, 1, -1, 1).to(query.device)
        page_visible = page_start.view(1, 1, 1, -1) <= query_pos
        page_ub = page_ub.masked_fill(~page_visible, float("-inf"))

        pages_budget = max(1, (budget + self.page_size - 1) // self.page_size)
        pages_budget = min(pages_budget, num_pages)
        _, top_pages = torch.topk(page_ub, k=pages_budget, dim=-1)

        batch, num_heads, num_queries = query.shape[0], query.shape[1], query.shape[2]
        all_token_idx = (
            top_pages.unsqueeze(-1) * self.page_size
            + torch.arange(self.page_size, device=query.device).view(1, 1, 1, 1, -1)
        ).view(batch, num_heads, num_queries, -1)
        all_token_idx = all_token_idx.clamp(max=kv_len - 1)

        # re-score the selected tokens exactly and keep the true top-`budget`
        gathered_scores = _causal_scores(query, keys, query_positions)
        exact = torch.gather(gathered_scores, -1, all_token_idx)
        k = min(budget, all_token_idx.shape[-1])
        _, local_top = torch.topk(exact, k=k, dim=-1)
        idx = torch.gather(all_token_idx, -1, local_top)
        exact_top = torch.gather(exact, -1, local_top)
        idx = torch.where(exact_top.isinf() & (exact_top < 0), torch.full_like(idx, -1), idx)
        if k < budget:
            pad = torch.full((*idx.shape[:-1], budget - k), -1, dtype=idx.dtype, device=idx.device)
            idx = torch.cat([idx, pad], dim=-1)
        return SelectionResult(indices=idx)
