"""Tests for test 1.9 (error compounding, §5.1.9).

CPU-only unit tests for the permutation test, the character-level
divergence approximation, and aggregation, plus a GPU pilot test for
the single-step-vs-accumulated KL comparison on real Qwen3-1.7B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.error_compounding import (
    aggregate_error_compounding,
    approximate_first_divergence_char,
    permutation_test_decision_point_kl,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


def test_aggregate_error_compounding_empty_input():
    assert aggregate_error_compounding(pd.DataFrame(), pd.DataFrame(), {})["n_rows"] == 0


def test_approximate_first_divergence_char_finds_first_diff():
    assert approximate_first_divergence_char("hello world", "hello there") == 6


def test_approximate_first_divergence_char_identical_returns_none():
    assert approximate_first_divergence_char("same text", "same text") is None


def test_approximate_first_divergence_char_one_is_prefix_of_other():
    assert approximate_first_divergence_char("hello", "hello world") is None


def test_permutation_test_decision_point_kl_empty_gap_returns_none():
    df = pd.DataFrame({"trace_id": [], "is_decision_point": [], "kl_accumulated": []})
    result = permutation_test_decision_point_kl(df, n_perm=50)
    assert result["observed_gap"] is None


def test_permutation_test_decision_point_kl_real_effect_gives_low_p_value():
    rng = np.random.default_rng(0)
    rows = []
    for trace_id in [f"t{i}" for i in range(5)]:
        for pos in range(40):
            is_dp = pos % 10 == 0  # 10% of positions are decision points
            kl = rng.normal(loc=5.0 if is_dp else 0.0, scale=0.5)
            rows.append({"trace_id": trace_id, "is_decision_point": is_dp, "kl_accumulated": kl})
    df = pd.DataFrame(rows)
    result = permutation_test_decision_point_kl(df, n_perm=500, seed=1)
    assert result["observed_gap"] > 3.0
    assert result["p_value"] < 0.05


def test_permutation_test_decision_point_kl_no_effect_gives_high_p_value():
    rng = np.random.default_rng(2)
    rows = []
    for trace_id in [f"t{i}" for i in range(5)]:
        for pos in range(40):
            is_dp = pos % 10 == 0
            kl = rng.normal(loc=0.0, scale=1.0)  # no real difference
            rows.append({"trace_id": trace_id, "is_decision_point": is_dp, "kl_accumulated": kl})
    df = pd.DataFrame(rows)
    result = permutation_test_decision_point_kl(df, n_perm=500, seed=3)
    assert result["p_value"] > 0.05


@pytest.fixture(scope="module")
def qwen_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN3_1_7B)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_1_7B, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = model.to("cuda")  # type: ignore[assignment]
    model.eval()
    return model, tok


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_run_compounding_for_trace_pilot_on_real_model(qwen_model_and_tokenizer):
    from sparsesel.analysis.phase1.concentration import generate_trace
    from sparsesel.analysis.phase1.error_compounding import run_compounding_for_trace

    model, tokenizer = qwen_model_and_tokenizer
    trace = generate_trace(
        model,
        tokenizer,
        "Explain in one short paragraph why the sky is blue.",
        trace_id="pilot_0",
        dataset="pilot",
        max_new_tokens=96,
    )
    df = run_compounding_for_trace(
        model,
        tokenizer,
        trace,
        decode_stride=16,
        budgets=(32, 64),
        num_sink=8,
        num_local=8,
    )
    assert len(df) > 0
    assert (df["kl_single_step"] >= -1e-6).all()
    assert (df["kl_accumulated"] >= -1e-6).all()
    assert bool(df["dense_entropy"].notna().all())
    assert df["is_decision_point"].sum() > 0
