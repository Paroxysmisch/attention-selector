"""Offline replay engine (§4.6): run any Selector over captured q/k/v and
score it against the true dense attention, without running the model.

Metrics per decode position (so they can be plotted against position):
- attention-mass recall: fraction of the true softmax mass covered by the
  selection
- top-k recall: fraction of the true top-k positions (by score) that the
  selector included
- relative error of the denominator (logsumexp) and of the attention
  output, using the selected subset's values
- selector compute time (wall clock, via the caller using torch events)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from sparsesel.gqa import expand_kv_heads
from sparsesel.selectors.base import Selector


@dataclass
class ReplayMetrics:
    mass_recall: Tensor  # (batch, num_q_heads, num_queries)
    topk_recall: Tensor
    denom_rel_error: Tensor
    output_rel_error: Tensor


def _dense_scores_and_weights(
    query: Tensor, keys: Tensor, query_positions: Tensor
) -> tuple[Tensor, Tensor]:
    num_q_heads = query.shape[1]
    k_exp = expand_kv_heads(keys, num_q_heads).float()
    q_f = query.float()
    kv_len = k_exp.shape[2]
    scale = 1.0 / (q_f.shape[-1] ** 0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_f, k_exp) * scale

    key_idx = torch.arange(kv_len, device=query.device).view(1, 1, 1, kv_len)
    query_pos = query_positions.view(1, 1, -1, 1).to(query.device)
    mask = key_idx > query_pos
    scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return scores, weights


def evaluate_selector(
    selector: Selector,
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    budget: int,
    query_positions: Tensor,
    topk_reference: int | None = None,
) -> ReplayMetrics:
    """Score one selector's selection against dense (ground-truth) attention.

    query: (batch, num_q_heads, num_queries, head_dim)
    keys, values: (batch, num_kv_heads, kv_len, head_dim)
    """
    scores, weights = _dense_scores_and_weights(query, keys, query_positions)
    num_q_heads = query.shape[1]
    v_exp = expand_kv_heads(values, num_q_heads).float()

    result = selector.select(query, keys, values, budget, query_positions)
    idx = result.indices  # (batch, num_q_heads, num_queries, budget)
    valid = idx >= 0
    safe_idx = idx.clamp(min=0)

    selected_weights = torch.gather(weights, -1, safe_idx) * valid
    mass_recall = selected_weights.sum(dim=-1)

    k_ref = topk_reference or budget
    _, true_topk = torch.topk(scores, k=min(k_ref, scores.shape[-1]), dim=-1)
    topk_recall = _set_overlap_fraction(safe_idx, valid, true_topk)

    selected_scores = torch.gather(scores, -1, safe_idx)
    selected_scores = selected_scores.masked_fill(~valid, float("-inf"))
    approx_denom = torch.logsumexp(selected_scores, dim=-1)
    true_denom = torch.logsumexp(scores, dim=-1)
    denom_rel_error = (approx_denom - true_denom).abs() / true_denom.abs().clamp_min(1e-6)

    # approximate output using ONLY the selected subset, renormalised
    selected_weights_sum = selected_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    renorm_weights = selected_weights / selected_weights_sum
    num_queries = safe_idx.shape[2]
    head_dim = v_exp.shape[-1]
    v_broadcast = v_exp.unsqueeze(2).expand(-1, -1, num_queries, -1, -1)  # (b,h,q,kv_len,d)
    gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, -1, -1, head_dim)
    selected_v = torch.gather(v_broadcast, 3, gather_idx)  # (b,h,q,budget,d)
    approx_output = (renorm_weights.unsqueeze(-1) * selected_v).sum(dim=-2)
    true_output = torch.einsum("bhqk,bhkd->bhqd", weights, v_exp)
    output_rel_error = (approx_output - true_output).norm(dim=-1) / true_output.norm(
        dim=-1
    ).clamp_min(1e-6)

    return ReplayMetrics(
        mass_recall=mass_recall,
        topk_recall=topk_recall,
        denom_rel_error=denom_rel_error,
        output_rel_error=output_rel_error,
    )


def _set_overlap_fraction(selected_idx: Tensor, valid: Tensor, true_topk: Tensor) -> Tensor:
    """Fraction of `true_topk` positions present in `selected_idx` (valid
    entries only), per (batch, head, query)."""
    batch, heads, num_queries, budget = selected_idx.shape
    k_ref = true_topk.shape[-1]
    # one-hot membership test via broadcasting comparison (small budgets/k_ref in Phase 0 usage)
    sel = selected_idx.unsqueeze(-1)  # (..., budget, 1)
    ref = true_topk.unsqueeze(-2)  # (..., 1, k_ref)
    match = (sel == ref) & valid.unsqueeze(-1)
    hits_per_ref_token = match.any(dim=-2)  # (..., k_ref)
    return hits_per_ref_token.float().sum(dim=-1) / k_ref
