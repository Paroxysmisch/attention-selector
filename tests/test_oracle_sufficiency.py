"""Tests for test 1.2a (oracle sufficiency budget sweep, §5.1.2a).

CPU-only unit tests for the KL/aggregation math, plus a GPU pilot test
on real Qwen3-1.7B validating the generate -> budget-sweep -> aggregate
pipeline before it's pointed at Qwen3-8B (see docs/PLAN_phase1.md §2
step 1), mirroring test_concentration.py and test_drift_pass.py.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.oracle_sufficiency import (
    aggregate_oracle_sufficiency,
    kl_divergence_rows,
    run_budget_sweep_for_trace,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


def test_kl_divergence_rows_is_zero_for_identical_logits():
    logits = torch.randn(5, 100)
    kl = kl_divergence_rows(logits, logits)
    assert kl.abs().max().item() < 1e-4


def test_kl_divergence_rows_is_nonnegative_and_grows_with_divergence():
    torch.manual_seed(0)
    dense = torch.randn(4, 50)
    near = dense + 0.01 * torch.randn(4, 50)
    far = dense + 5.0 * torch.randn(4, 50)

    kl_near = kl_divergence_rows(dense, near)
    kl_far = kl_divergence_rows(dense, far)
    assert (kl_near >= -1e-6).all()
    assert (kl_far >= -1e-6).all()
    assert kl_far.mean().item() > kl_near.mean().item()


def test_aggregate_oracle_sufficiency_empty_input():
    assert aggregate_oracle_sufficiency(pd.DataFrame())["n_rows"] == 0


def test_aggregate_oracle_sufficiency_finds_steep_drop_and_topp_match():
    rows = []
    # a strictly decreasing KL-vs-budget curve across 3 traces x 4 positions
    kl_by_budget = {128: 2.0, 512: 1.0, 2048: 0.1, 4096: 0.01}
    for trace_id in ("t0", "t1", "t2"):
        for pos in range(4):
            for budget, kl in kl_by_budget.items():
                rows.append(
                    {
                        "trace_id": trace_id,
                        "dataset": "synthetic",
                        "decode_position": pos,
                        "rule": "topk",
                        "budget_requested": budget,
                        "mean_actual_set_size": float(budget),
                        "kl_nats": kl,
                    }
                )
            # top-p lands between the 512 and 2048 points, using fewer keys
            # than the top-k budget that matches its KL
            rows.append(
                {
                    "trace_id": trace_id,
                    "dataset": "synthetic",
                    "decode_position": pos,
                    "rule": "topp_0.99",
                    "budget_requested": 10**7,
                    "mean_actual_set_size": 300.0,
                    "kl_nats": 0.5,
                }
            )
    df = pd.DataFrame(rows)
    agg = aggregate_oracle_sufficiency(df)

    assert agg["n_traces"] == 3
    drop = agg["steep_drop_512_to_2048"]
    assert drop["median_kl_at_512"] == pytest.approx(1.0)
    assert drop["median_kl_at_2048"] == pytest.approx(0.1)
    assert drop["ratio_512_over_2048"] == pytest.approx(10.0)

    match = agg["topp_vs_topk_matching_budget"]
    # top-p's median KL (0.5) sits between the 512 (KL=1.0) and 2048
    # (KL=0.1) top-k points, so 2048 is the smallest budget that matches it.
    assert match["smallest_topk_budget_matching_topp_kl"] == 2048.0
    # top-p used only ~300 keys on average to get there -- a lower
    # average budget than the matching top-k budget of 2048.
    assert match["topp_beats_topk_at_lower_avg_budget"] is True


@pytest.fixture(scope="module")
def qwen_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN3_1_7B)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_1_7B, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = model.to("cuda")  # type: ignore[assignment]
    model.eval()
    return model, tokenizer


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_budget_sweep_pilot_on_real_model(qwen_model_and_tokenizer):
    """Pilot (§2 step 1 of the plan): KL should shrink as budget grows,
    and shrink to ~0 once the budget covers (close to) the full context
    -- a sanity check that the engine's single-step mode actually
    changes only the sparsified rows' own logits, not anything else."""
    from sparsesel.analysis.phase1.concentration import generate_trace

    model, tokenizer = qwen_model_and_tokenizer
    trace = generate_trace(
        model,
        tokenizer,
        "Explain in one short paragraph why the sky is blue.",
        trace_id="pilot_0",
        dataset="pilot",
        max_new_tokens=96,
    )

    df = run_budget_sweep_for_trace(
        model,
        trace,
        decode_stride=16,
        budgets=(8, 32, 4096),
        top_p=0.99,
    )
    assert len(df) > 0

    topk = df[df["rule"] == "topk"]
    median_by_budget = topk.groupby("budget_requested")["kl_nats"].median()
    assert median_by_budget[8] >= median_by_budget[32] - 1e-6
    assert median_by_budget[32] >= median_by_budget[4096] - 1e-6
    # at budget=4096 the sparse set covers the whole short pilot
    # sequence (well under 4096 tokens), so it should match dense closely.
    assert median_by_budget[4096] < 0.05

    topp = df[df["rule"] == "topp_0.99"]
    assert len(topp) > 0
    assert (topp["kl_nats"] >= -1e-6).all()
