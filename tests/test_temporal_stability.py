"""Tests for test 1.4 (temporal stability, §5.1.4).

CPU-only unit tests for the R(Δ) math and the aggregation logic, plus
a GPU pilot test on real Qwen3-1.7B validating the full
generate -> capture -> analyze -> aggregate pipeline before pointing
it at Qwen3-8B, mirroring every other Phase 1 test's pilot.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.temporal_stability import (
    TemporalStabilityConfig,
    aggregate_temporal_stability,
    compute_r_delta_for_head,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


def test_aggregate_temporal_stability_empty_input():
    assert aggregate_temporal_stability(pd.DataFrame(), pd.DataFrame(), num_layers=4)["n_rows"] == 0


def test_compute_r_delta_identical_distribution_gives_r_equal_one():
    # a_t == a_{t+delta} for every row (attention distribution frozen
    # over time): the old top-k set is exactly the best possible set
    # at every horizon, so R(delta) should be ~1 everywhere.
    torch.manual_seed(0)
    n, kv_len = 50, 300
    pos = torch.arange(200, 200 + n)
    # mass supported only on [0, 150): causally visible and outside the
    # sink/local-excluded region for every row (smallest pos is 200, so
    # no row's own position or local window ever truncates this support)
    # -- a genuinely stationary distribution, not an artifact of
    # per-row causal renormalization.
    base = torch.zeros(kv_len)
    base[:150] = torch.rand(150)
    base = base / base.sum()
    w = base.unsqueeze(0).expand(n, kv_len).clone()

    cfg = TemporalStabilityConfig(layers=[0], budget=64, num_sink=8, num_local=8, anchor_stride=1)
    out = compute_r_delta_for_head(w, pos, cfg, device=torch.device("cpu"))
    for delta, r in out.items():
        valid = r[~torch.isnan(r)]
        assert valid.numel() > 0, f"delta={delta} produced no valid rows"
        assert torch.allclose(
            valid, torch.ones_like(valid), atol=1e-3
        ), f"delta={delta}: expected R~=1 for a frozen distribution, got {valid}"


def test_compute_r_delta_shifted_mass_gives_low_r():
    # the top-k set at t concentrates entirely on one key; by t+delta
    # the real mass has moved entirely to a *different* key outside
    # that set -- reuse should score ~0, not ~1.
    n, kv_len = 20, 300
    pos = torch.arange(200, 200 + n)
    w = torch.zeros(n, kv_len)
    for i in range(n):
        # mass concentrated at a key that drifts linearly with i,
        # staying within sink/local-excluded, causally-visible range.
        hot = 150 + i
        w[i, hot] = 1.0

    cfg = TemporalStabilityConfig(layers=[0], budget=10, num_sink=2, num_local=2, anchor_stride=1)
    out = compute_r_delta_for_head(w, pos, cfg, device=torch.device("cpu"))
    r8 = out[8]
    valid = r8[~torch.isnan(r8)]
    assert valid.numel() > 0
    assert valid.mean().item() < 0.2


def test_aggregate_temporal_stability_reuse_horizon_and_change_points():
    rdelta_rows = []
    for delta, med in [(1, 0.99), (2, 0.97), (4, 0.9), (8, 0.5)]:
        rdelta_rows.append(
            {
                "trace_id": "t0",
                "dataset": "synthetic",
                "layer": 0,
                "delta": delta,
                "median_r": med,
                "q25_r": med - 0.05,
                "q75_r": med + 0.0,
                "n": 10,
            }
        )
    rdelta_df = pd.DataFrame(rdelta_rows)

    position_rows = [
        {
            "position": 100 + i,
            "token_text": "Wait" if i == 2 else "foo",
            "is_newline": False,
            "is_reflection": i == 2,
            "is_digit": False,
            "is_think_end": False,
            "avg_r1": 0.3 if i == 2 else 0.95,
            "dist_to_prompt_end": i,
            "trace_id": "t0",
            "dataset": "synthetic",
            "is_change_point": i == 2,
        }
        for i in range(5)
    ]
    position_df = pd.DataFrame(position_rows)

    agg = aggregate_temporal_stability(rdelta_df, position_df, num_layers=1)
    assert agg["reuse_horizon_delta_star"]["0"] == 2  # largest delta with median_r >= 0.95
    assert agg["change_points"]["by_token_type"]["is_reflection"]["change_point_rate"] == 1.0
    assert agg["change_points"]["overall_change_point_rate"] == pytest.approx(0.2)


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
def test_temporal_stability_pilot_on_real_model(qwen_model_and_tokenizer):
    from sparsesel.analysis.phase1.concentration import generate_trace
    from sparsesel.analysis.phase1.temporal_stability import analyze_trace

    model, tokenizer = qwen_model_and_tokenizer
    trace = generate_trace(
        model,
        tokenizer,
        "Explain in one short paragraph why the sky is blue.",
        trace_id="pilot_0",
        dataset="pilot",
        max_new_tokens=80,
    )
    cfg = TemporalStabilityConfig(
        layers=[0, 1],
        deltas=(1, 2, 4, 8),
        anchor_stride=2,
        budget=32,
        num_sink=8,
        num_local=8,
    )
    rdelta_df, position_df = analyze_trace(model, tokenizer, trace, cfg)
    assert len(rdelta_df) > 0
    assert set(rdelta_df["layer"].unique()) <= {0, 1}
    assert (rdelta_df["median_r"].dropna() >= 0).all()
    assert (rdelta_df["median_r"].dropna() <= 1.0 + 1e-3).all()
    assert len(position_df) > 0
    assert bool(position_df["avg_r1"].notna().any())
