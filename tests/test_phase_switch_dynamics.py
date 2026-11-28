"""Tests for test 1.7 (phase-switch dynamics, §5.1.7).

CPU-only unit tests for boundary location, the detectability-probe
fit, and the aggregation logic (using the real Qwen3-1.7B tokenizer,
which needs no GPU), plus a GPU pilot test on the real model
validating the full analyze_trace pipeline before pointing it at
Qwen3-8B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.concentration import GeneratedTrace
from sparsesel.analysis.phase1.phase_switch_dynamics import (
    PhaseSwitchDynamicsConfig,
    aggregate_phase_switch_dynamics,
    fit_detectability_probes,
    locate_boundaries,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN3_1_7B)


def test_aggregate_phase_switch_dynamics_empty_input():
    assert aggregate_phase_switch_dynamics(pd.DataFrame(), [], {})["n_rows"] == 0


def test_locate_boundaries_prompt_end_always_present(tokenizer):
    prompt = "What is 2 + 2?"
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    generated = tokenizer("The answer is 4.", return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ]
    full = torch.cat([prompt_ids, generated], dim=1)
    trace = GeneratedTrace(
        trace_id="t0",
        dataset="aime",
        prompt_len=prompt_ids.shape[1],
        total_len=full.shape[1],
        input_ids=full,
    )
    events = locate_boundaries(trace, tokenizer, prompt, {})
    kinds = [e.kind for e in events]
    assert "prompt_end" in kinds
    assert events[0].kind == "prompt_end"
    assert events[0].position == trace.prompt_len


def test_locate_boundaries_finds_thinking_end(tokenizer):
    prompt = "What is 2 + 2?"
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    generated_text = "<think>\nLet me think.\n</think>\nThe answer is 4."
    generated = tokenizer(generated_text, return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ]
    full = torch.cat([prompt_ids, generated], dim=1)
    trace = GeneratedTrace(
        trace_id="t0",
        dataset="aime",
        prompt_len=prompt_ids.shape[1],
        total_len=full.shape[1],
        input_ids=full,
    )
    events = locate_boundaries(trace, tokenizer, prompt, {})
    kinds = {e.kind for e in events}
    assert "thinking_end" in kinds
    assert "answer_start" in kinds
    thinking_end = next(e for e in events if e.kind == "thinking_end")
    assert trace.prompt_len < thinking_end.position < trace.total_len


def test_fit_detectability_probes_too_few_rows_returns_empty():
    df = pd.DataFrame(
        {
            "entropy": [0.1, 0.2],
            "is_digit": [False, True],
            "is_reflection": [False, False],
            "is_newline": [False, False],
            "resid_norm_delta": [0.0, 0.1],
            "prev_non_local_mass": [0.1, 0.2],
            "label_h1": [False, True],
            "label_h4": [False, True],
            "label_h8": [False, True],
        }
    )
    assert fit_detectability_probes(df) == {}


def test_fit_detectability_probes_separable_signal_gives_high_auroc():
    rng = np.random.default_rng(0)
    n = 400
    entropy = rng.normal(size=n)
    label = entropy > 0  # perfectly separable by entropy alone
    df = pd.DataFrame(
        {
            "entropy": entropy,
            "is_digit": rng.integers(0, 2, n).astype(bool),
            "is_reflection": rng.integers(0, 2, n).astype(bool),
            "is_newline": rng.integers(0, 2, n).astype(bool),
            "resid_norm_delta": rng.normal(size=n),
            "prev_non_local_mass": rng.random(n),
            "label_h1": label,
            "label_h4": label,
            "label_h8": label,
        }
    )
    results = fit_detectability_probes(df)
    assert results["1"]["auroc"] > 0.9
    assert results["1"]["auroc_ci95"] is not None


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
def test_phase_switch_dynamics_pilot_on_real_model(qwen_model_and_tokenizer):
    from sparsesel.analysis.phase1.concentration import generate_trace
    from sparsesel.analysis.phase1.phase_switch_dynamics import analyze_trace

    model, tokenizer = qwen_model_and_tokenizer
    prompt = "What is 2 + 2? Answer briefly."
    trace = generate_trace(
        model,
        tokenizer,
        prompt,
        trace_id="pilot_0",
        dataset="aime",
        max_new_tokens=64,
        use_chat_template=True,
    )
    cfg = PhaseSwitchDynamicsConfig(
        layers=[0, 1],
        budget=32,
        num_sink=8,
        num_local=8,
        decode_stride=4,
        window_radius=16,
        prompt_sample_stride=4,
    )
    whole_df, event_df, needle = analyze_trace(model, tokenizer, trace, prompt, {}, cfg)
    assert len(whole_df) > 0
    assert "entropy" in whole_df.columns
    assert "label_h1" in whole_df.columns
    assert len(event_df) > 0
    assert "prompt_end" in event_df["boundary_kind"].unique()
    assert needle == {}  # aime traces have no planted fact


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_phase_switch_dynamics_needle_visibility_on_real_model(qwen_model_and_tokenizer):
    """Regression test for the fixed_mask indexing bug that crashed the
    real Qwen3-8B job (fixed_mask is (n, kv_len), no head dim, unlike
    candidate/buf) -- exercises compute_needle_visibility, which the
    generic AIME pilot above never reaches (needs a phase_switch
    trace with a real fact span)."""
    from sparsesel.analysis.phase1.concentration import generate_trace
    from sparsesel.analysis.phase1.phase_switch_dynamics import analyze_trace
    from sparsesel.data.phase_switch import generate_phase_switch_item

    model, tokenizer = qwen_model_and_tokenizer
    item = generate_phase_switch_item(tokenizer, target_prompt_tokens=200, seed=0)
    trace = generate_trace(
        model,
        tokenizer,
        item.prompt,
        trace_id="pilot_needle",
        dataset="phase_switch",
        max_new_tokens=64,
        use_chat_template=True,
    )
    cfg = PhaseSwitchDynamicsConfig(
        layers=[0, 1],
        budget=32,
        num_sink=8,
        num_local=8,
        decode_stride=4,
        window_radius=16,
        prompt_sample_stride=4,
    )
    meta = {
        "fact_char_position": item.fact_char_position,
        "end_of_prompt_char_position": item.end_of_prompt_char_position,
        "fact_value": item.fact_value,
    }
    whole_df, event_df, needle = analyze_trace(model, tokenizer, trace, item.prompt, meta, cfg)
    assert needle != {}
    assert "in_topk_by_budget" in needle
    assert "steps_before_answer_mass_rises" in needle
