"""Tests for test 1.8 (layer sensitivity, §5.1.8).

CPU-only unit tests for the aggregation math, plus a GPU pilot test on
real Qwen3-1.7B validating the generate -> per-layer-ablation +
grad-sensitivity -> aggregate pipeline before it's pointed at
Qwen3-8B, mirroring test_oracle_sufficiency.py.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.layer_sensitivity import (
    aggregate_layer_sensitivity,
    run_layer_sensitivity_for_trace,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


def test_aggregate_layer_sensitivity_empty_input():
    assert aggregate_layer_sensitivity(pd.DataFrame(), num_layers=4)["n_rows"] == 0


def test_aggregate_layer_sensitivity_finds_middle_peak_and_regions():
    # synthetic 6-layer curve, both metrics peaking at layer 3 (middle),
    # low at the first two and last layer -- exactly the P1.8 shape.
    ablation_by_layer = {0: 0.3, 1: 0.2, 2: 0.5, 3: 0.9, 4: 0.4, 5: 0.05}
    grad_by_layer = {0: 0.25, 1: 0.15, 2: 0.6, 3: 1.0, 4: 0.5, 5: 0.02}
    rows = []
    for trace_id in ("t0", "t1"):
        for pos in range(3):
            for layer in range(6):
                rows.append(
                    {
                        "trace_id": trace_id,
                        "dataset": "synthetic",
                        "decode_position": pos,
                        "layer": layer,
                        "metric": "ablation_kl",
                        "value": ablation_by_layer[layer],
                    }
                )
                rows.append(
                    {
                        "trace_id": trace_id,
                        "dataset": "synthetic",
                        "decode_position": pos,
                        "layer": layer,
                        "metric": "grad_norm",
                        "value": grad_by_layer[layer],
                    }
                )
    df = pd.DataFrame(rows)
    agg = aggregate_layer_sensitivity(df, num_layers=6)

    assert agg["n_traces"] == 2
    assert agg["argmax_layer"]["ablation_kl"] == 3
    assert agg["argmax_layer"]["grad_norm"] == 3
    # the two curves are monotonically related here, so spearman corr
    # should be strongly positive.
    assert agg["spearman_corr_ablation_vs_grad"] > 0.9

    regions = agg["mean_by_region"]
    # middle third of 6 layers is layers [2,4), first two are [0,2)
    assert (
        regions["middle_third_layers"]["ablation_kl"] > regions["first_two_layers"]["ablation_kl"]
    )
    assert regions["first_two_layers"]["ablation_kl"] > regions["last_sixth_layers"]["ablation_kl"]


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
def test_layer_sensitivity_pilot_on_real_model(qwen_model_and_tokenizer):
    """Pilot (mirrors 1.2a's own pilot test): both measures should
    produce finite, non-negative values for every layer, and ablating
    a layer should never improve on dense (KL >= 0)."""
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
    num_layers = model.config.num_hidden_layers

    df = run_layer_sensitivity_for_trace(
        model,
        trace,
        decode_stride=32,
        layers=list(range(num_layers)),
        budget=64,
        num_sink=16,
        num_local=16,
    )
    assert len(df) > 0

    ablation: pd.DataFrame = df[df["metric"] == "ablation_kl"]  # type: ignore[assignment]
    assert set(ablation["layer"].unique()) == set(range(num_layers))
    assert (ablation["value"] >= -1e-6).all()
    assert bool(ablation["value"].notna().all())

    grad: pd.DataFrame = df[df["metric"] == "grad_norm"]  # type: ignore[assignment]
    assert set(grad["layer"].unique()) == set(range(num_layers))
    assert (grad["value"] >= 0).all()
    assert grad["value"].sum() > 0  # gradients actually flowed somewhere
