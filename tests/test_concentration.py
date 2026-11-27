"""Pilot test for the concentration analysis (§5.1.1), on real
Qwen3-1.7B with a couple of short generations -- validates the
generate -> online-pass -> aggregate pipeline before it's pointed at
Qwen3-8B (see docs/PLAN_phase1.md §2 step 1)."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.concentration import (
    aggregate_concentration,
    analyze_trace,
    generate_trace,
    position_bin,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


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


def test_position_bin_log_scale_edges():
    s = pd.Series([0, 511, 512, 1500, 20000])
    bins = position_bin(s)
    assert str(bins[0]) == "[0,512)"
    assert str(bins[1]) == "[0,512)"
    assert str(bins[2]) == "[512,1024)"
    assert str(bins[4]) == "[16384,32768)"


def test_pilot_two_traces_end_to_end(qwen_model_and_tokenizer):
    model, tokenizer = qwen_model_and_tokenizer
    prompts = [
        "What is 17 * 23? Show your reasoning step by step.",
        "Explain the water cycle in a few sentences, then summarize it in one word.",
    ]

    dfs = []
    for i, prompt in enumerate(prompts):
        trace = generate_trace(
            model, tokenizer, prompt, trace_id=f"pilot_{i}", dataset="pilot", max_new_tokens=48
        )
        df = analyze_trace(model, trace, decode_stride=4, prompt_stride=8, layers={0, 13, 27})
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)

    assert set(full["layer"].unique()) <= {0, 13, 27}
    assert full["tokens_to_0.99_extra"].min() >= 0
    # k_0.5 <= k_0.9 <= k_0.99 at every row (monotonic in mass threshold)
    assert (full["tokens_to_0.9_extra"] <= full["tokens_to_0.99_extra"]).all()

    agg = aggregate_concentration(full)
    assert agg["n_traces"] == 2
    assert len(agg["by_layer_head"]) == 3 * full["head"].nunique()
    assert "frac_heads_with_ratio_gt_4" in agg
    assert 0.0 <= agg["frac_heads_with_ratio_gt_4"] <= 1.0
