"""Unit tests for the offline replay engine / metrics (§4.6)."""

from __future__ import annotations

import torch

from sparsesel.metrics.replay import evaluate_selector
from sparsesel.selectors.native import OracleTopK, RandomSelector

torch.manual_seed(0)


def test_oracle_topk_at_full_budget_is_near_perfect():
    """When budget == kv_len, oracle top-k selects everything: recall and
    output error should be (numerically) exact."""
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 4, 2, 16, 8
    q_full = torch.randn(batch, num_q_heads, kv_len, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    v = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    query_positions = torch.tensor([15])
    q = q_full[:, :, query_positions, :]

    sel = OracleTopK()
    metrics = evaluate_selector(sel, q, k, v, budget=kv_len, query_positions=query_positions)

    assert torch.allclose(metrics.mass_recall, torch.ones_like(metrics.mass_recall), atol=1e-4)
    assert torch.allclose(
        metrics.output_rel_error, torch.zeros_like(metrics.output_rel_error), atol=1e-3
    )
    assert torch.allclose(
        metrics.denom_rel_error, torch.zeros_like(metrics.denom_rel_error), atol=1e-3
    )


def test_oracle_topk_beats_random_on_mass_recall():
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 2, 1, 64, 16
    q_full = torch.randn(batch, num_q_heads, kv_len, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    v = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    query_positions = torch.tensor([63])
    q = q_full[:, :, query_positions, :]
    budget = 8

    oracle_metrics = evaluate_selector(OracleTopK(), q, k, v, budget, query_positions)
    random_metrics = evaluate_selector(RandomSelector(seed=1), q, k, v, budget, query_positions)

    assert oracle_metrics.mass_recall.mean() >= random_metrics.mass_recall.mean()
    assert oracle_metrics.output_rel_error.mean() <= random_metrics.output_rel_error.mean()


def test_topk_recall_is_one_when_reference_equals_budget():
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 1, 1, 20, 8
    q_full = torch.randn(batch, num_q_heads, kv_len, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    v = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    query_positions = torch.tensor([19])
    q = q_full[:, :, query_positions, :]
    budget = 5

    metrics = evaluate_selector(
        OracleTopK(), q, k, v, budget, query_positions, topk_reference=budget
    )
    assert torch.allclose(metrics.topk_recall, torch.ones_like(metrics.topk_recall))
