"""Tests for test 1.5 (cross-layer/head overlap, §5.1.5).

CPU-only unit tests for the recall math and aggregation logic, plus a
GPU pilot test on real Qwen3-1.7B validating the full pipeline before
pointing it at Qwen3-8B.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.cross_layer_overlap import (
    CrossLayerConfig,
    aggregate_cross_layer_overlap,
    compute_cross_layer_recall,
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


def test_aggregate_cross_layer_overlap_empty_input():
    assert (
        aggregate_cross_layer_overlap(pd.DataFrame(), pd.DataFrame(), num_layers=4)["n_rows"] == 0
    )


def test_compute_cross_layer_recall_identical_layers_gives_full_recall():
    # two layers with the *same* distribution: layer 0's selection,
    # applied to layer 1, should recover ~all of layer 1's own mass
    # within that selection (recall ~= the selection's own captured
    # mass under layer 0, which is high by construction).
    num_kv_heads, n, kv_len = 2, 5, 200
    pos = torch.arange(150, 150 + n)
    base = torch.zeros(kv_len)
    base[:100] = torch.rand(100)
    base = base / base.sum()
    buf = base.view(1, 1, kv_len).expand(num_kv_heads, n, kv_len).clone()

    layer_grouped = {0: (pos, buf.clone()), 1: (pos, buf.clone())}
    cfg = CrossLayerConfig(budget=40, num_sink=4, num_local=4)
    df = compute_cross_layer_recall(layer_grouped, cfg)

    r01: pd.Series = df[(df["layer_l"] == 0) & (df["layer_lp"] == 1)]["recall"]  # type: ignore[assignment]
    r00: pd.Series = df[(df["layer_l"] == 0) & (df["layer_lp"] == 0)]["recall"]  # type: ignore[assignment]
    assert len(r01) > 0 and len(r00) > 0
    assert np.allclose(r01.to_numpy(), r00.to_numpy(), atol=1e-5)


def test_compute_cross_layer_recall_disjoint_layers_gives_low_recall():
    # layer 0's mass concentrates on keys [0,50); layer 1's on keys
    # [100,150) -- disjoint supports, so layer 0's selection should
    # recall almost none of layer 1's mass.
    num_kv_heads, n, kv_len = 2, 4, 200
    pos = torch.arange(160, 160 + n)
    base0 = torch.zeros(kv_len)
    base0[:50] = torch.rand(50)
    base0 = base0 / base0.sum()
    base1 = torch.zeros(kv_len)
    base1[100:150] = torch.rand(50)
    base1 = base1 / base1.sum()
    buf0 = base0.view(1, 1, kv_len).expand(num_kv_heads, n, kv_len).clone()
    buf1 = base1.view(1, 1, kv_len).expand(num_kv_heads, n, kv_len).clone()

    layer_grouped = {0: (pos, buf0), 1: (pos, buf1)}
    cfg = CrossLayerConfig(budget=60, num_sink=4, num_local=4)
    df = compute_cross_layer_recall(layer_grouped, cfg)

    r01: pd.Series = df[(df["layer_l"] == 0) & (df["layer_lp"] == 1)]["recall"]  # type: ignore[assignment]
    assert len(r01) > 0
    assert r01.mean() < 0.1


def test_aggregate_cross_layer_overlap_block_radius():
    rows = []
    # 3 layers, all pairs recall 0.95 -- a fully-connected block.
    for ly in range(3):
        for lp in range(3):
            rows.append(
                {
                    "layer_l": ly,
                    "layer_lp": lp,
                    "position": 0,
                    "recall": 0.95,
                    "trace_id": "t0",
                    "dataset": "d",
                }
            )
    cross_df = pd.DataFrame(rows)
    agg = aggregate_cross_layer_overlap(cross_df, pd.DataFrame(), num_layers=3)
    assert agg["mutual_recall_block_radius"]["1"] >= 1  # middle layer covers both neighbors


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
def test_cross_layer_overlap_pilot_on_real_model(qwen_model_and_tokenizer):
    from sparsesel.analysis.phase1.concentration import generate_trace
    from sparsesel.analysis.phase1.cross_layer_overlap import analyze_trace

    model, tokenizer = qwen_model_and_tokenizer
    trace = generate_trace(
        model,
        tokenizer,
        "Explain in one short paragraph why the sky is blue.",
        trace_id="pilot_0",
        dataset="pilot",
        max_new_tokens=80,
    )
    num_layers = model.config.num_hidden_layers
    cfg = CrossLayerConfig(budget=32, num_sink=8, num_local=8, decode_stride=32)
    cross_df, within_df = analyze_trace(model, trace, cfg)

    assert len(cross_df) > 0
    assert set(cross_df["layer_l"].unique()) == set(range(num_layers))
    assert (cross_df["recall"] >= -1e-6).all()
    assert (cross_df["recall"] <= 1.0 + 1e-3).all()
    # every layer recalls ~all of its *own* selection's mass by construction
    self_recall: pd.Series = cross_df[cross_df["layer_l"] == cross_df["layer_lp"]]["recall"]  # type: ignore[assignment]
    assert self_recall.median() > 0.5

    assert len(within_df) > 0
    assert (within_df["kv_group_coverage"] >= -1e-6).all()
    assert (within_df["union_coverage"] >= within_df["kv_group_coverage"] - 1e-5).all()
