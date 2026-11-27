"""Oracle attention statistics (§4.5), computed on GPU, never stored as
full attention matrices.

For each (batch, head, query position) this computes, from q/k/v:
- tokens needed to reach p in {0.5, 0.9, 0.95, 0.99} of the attention mass
- entropy of the attention distribution
- log-sum-exp (the softmax denominator, in log-space)
- mass on the first `num_sink` tokens
- mass within each local window W (last W keys before the query, causal)
- mass on prompt tokens vs. generated tokens (given a prompt/gen split)

All functions take q, k with shape (batch, num_q_heads, seq_len, head_dim)
and (batch, num_kv_heads, kv_len, head_dim) respectively (post-RoPE), and
handle GQA by repeating k along the head dimension internally.
"""

from __future__ import annotations

import torch
from torch import Tensor

from sparsesel.gqa import expand_kv_heads as _expand_kv_heads


def causal_attention_weights(
    q: Tensor,
    k: Tensor,
    query_positions: Tensor,
) -> Tensor:
    """Full softmax attention weights for the given query positions only.

    q: (batch, num_q_heads, num_queries, head_dim) -- the q vectors AT the
       given query_positions.
    k: (batch, num_kv_heads, kv_len, head_dim)
    query_positions: (num_queries,) absolute position of each query in q,
       used for causal masking against the kv_len axis (key position i is
       visible to query position p iff i <= p).

    Returns attention weights (batch, num_q_heads, num_queries, kv_len),
    float32, summing to 1 over the last axis.
    """
    num_q_heads = q.shape[1]
    k_exp = _expand_kv_heads(k, num_q_heads).float()
    q_f = q.float()
    kv_len = k_exp.shape[2]

    scale = 1.0 / (q_f.shape[-1] ** 0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_f, k_exp) * scale

    key_idx = torch.arange(kv_len, device=q.device).view(1, 1, 1, kv_len)
    query_pos = query_positions.view(1, 1, -1, 1).to(q.device)
    mask = key_idx > query_pos
    scores = scores.masked_fill(mask, float("-inf"))

    return torch.softmax(scores, dim=-1)


def tokens_to_mass(weights: Tensor, thresholds: list[float]) -> dict[float, Tensor]:
    """Number of top-mass tokens needed to reach each threshold.

    weights: (..., kv_len) attention weights summing to 1 on the last axis.
    Returns {p: tensor of shape weights.shape[:-1]} with the count of
    (sorted-descending) tokens whose cumulative mass first reaches p.
    """
    sorted_weights, _ = torch.sort(weights, dim=-1, descending=True)
    cum = torch.cumsum(sorted_weights, dim=-1)
    out: dict[float, Tensor] = {}
    for p in thresholds:
        reached = cum >= p
        # first index where cumulative mass >= p; +1 for a 1-indexed count
        idx = torch.argmax(reached.int(), dim=-1) + 1
        # rows that never reach p (shouldn't happen since cum ends at ~1.0,
        # but guard against float error) get the full length.
        never_reached = ~reached.any(dim=-1)
        idx = torch.where(never_reached, torch.full_like(idx, weights.shape[-1]), idx)
        out[p] = idx
    return out


def tokens_to_mass_extra(
    weights: Tensor,
    query_positions: Tensor,
    thresholds: list[float],
    num_sink: int = 128,
    num_local: int = 128,
) -> dict[float, Tensor]:
    """k_p^+(n) (Phase 1 §5.1.1): additional tokens *beyond* a fixed
    sink(first `num_sink`) + local(last `num_local`) set needed to reach
    mass p, i.e. what a selector actually has to find after the fixed set
    is already free. 0 if sink+local alone already reaches p.

    weights: (batch, num_heads, num_queries, kv_len).
    query_positions: (num_queries,) absolute position of each query, used
       to define the local window (causal: key <= query).
    Returns {p: tensor of shape weights.shape[:-1]}.
    """
    kv_len = weights.shape[-1]
    device = weights.device
    key_idx = torch.arange(kv_len, device=device).view(1, -1)
    pos = query_positions.view(-1, 1)
    sink_mask = key_idx < num_sink
    local_mask = (key_idx <= pos) & (key_idx > pos - num_local)
    fixed_mask = (sink_mask | local_mask).view(1, 1, -1, kv_len)

    fixed_captured = weights.masked_fill(~fixed_mask, 0.0).sum(dim=-1)
    extra_weights = weights.masked_fill(fixed_mask, 0.0)
    sorted_extra, _ = torch.sort(extra_weights, dim=-1, descending=True)
    cum_extra = torch.cumsum(sorted_extra, dim=-1)
    total_cum = fixed_captured.unsqueeze(-1) + cum_extra

    out: dict[float, Tensor] = {}
    for p in thresholds:
        reached = total_cum >= p
        idx = torch.argmax(reached.int(), dim=-1) + 1
        never_reached = ~reached.any(dim=-1)
        idx = torch.where(never_reached, torch.full_like(idx, kv_len), idx)
        already = fixed_captured >= p
        idx = torch.where(already, torch.zeros_like(idx), idx)
        out[p] = idx
    return out


def entropy(weights: Tensor, eps: float = 1e-12) -> Tensor:
    """Shannon entropy (nats) of the attention distribution, last axis."""
    safe_w = weights.clamp_min(eps)
    return -(safe_w * safe_w.log()).sum(dim=-1)


def log_sum_exp_denominator(
    q: Tensor,
    k: Tensor,
    query_positions: Tensor,
) -> Tensor:
    """The softmax denominator in log-space: logsumexp over visible keys."""
    num_q_heads = q.shape[1]
    k_exp = _expand_kv_heads(k, num_q_heads).float()
    q_f = q.float()
    kv_len = k_exp.shape[2]

    scale = 1.0 / (q_f.shape[-1] ** 0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_f, k_exp) * scale

    key_idx = torch.arange(kv_len, device=q.device).view(1, 1, 1, kv_len)
    query_pos = query_positions.view(1, 1, -1, 1).to(q.device)
    mask = key_idx > query_pos
    scores = scores.masked_fill(mask, float("-inf"))

    return torch.logsumexp(scores, dim=-1)


def sink_mass(weights: Tensor, num_sink: int = 128) -> Tensor:
    """Mass on the first `num_sink` key positions."""
    n = min(num_sink, weights.shape[-1])
    return weights[..., :n].sum(dim=-1)


def local_window_mass(weights: Tensor, query_positions: Tensor, window: int) -> Tensor:
    """Mass within the last `window` keys before (and including) each query,
    i.e. key positions in (query_pos - window, query_pos], causal-clipped.

    weights: (batch, heads, num_queries, kv_len)
    query_positions: (num_queries,)
    """
    kv_len = weights.shape[-1]
    key_idx = torch.arange(kv_len, device=weights.device).view(1, 1, 1, kv_len)
    query_pos = query_positions.view(1, 1, -1, 1).to(weights.device)
    in_window = (key_idx <= query_pos) & (key_idx > query_pos - window)
    return (weights * in_window).sum(dim=-1)


def prompt_vs_generated_mass(weights: Tensor, prompt_len: int) -> tuple[Tensor, Tensor]:
    """Mass on prompt tokens (key idx < prompt_len) vs generated tokens."""
    kv_len = weights.shape[-1]
    prompt_mass = weights[..., :prompt_len].sum(dim=-1)
    gen_mass = weights[..., prompt_len:kv_len].sum(dim=-1)
    return prompt_mass, gen_mass
