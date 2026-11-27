"""Tests for the online analysis pass (§4.3): layer/position filtering,
and consistency against Phase 0's stored-tensor + post-hoc computation
on a real model (the two code paths must agree on the same input)."""

from __future__ import annotations

import pytest
import torch

from sparsesel.analysis.phase1.online_pass import OnlinePass, OnlinePassConfig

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


def test_only_configured_layers_recorded(qwen_model_and_tokenizer):
    model, tokenizer = qwen_model_and_tokenizer
    inputs = tokenizer("A short sentence to attend over.", return_tensors="pt").to("cuda")

    cfg = OnlinePassConfig(layers={0, 2})
    op = OnlinePass(cfg)
    op.install(model)
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        op.uninstall(model)

    df = op.to_dataframe()
    assert set(df["layer"].unique().tolist()) == {0, 2}


def test_query_position_filter_restricts_rows(qwen_model_and_tokenizer):
    model, tokenizer = qwen_model_and_tokenizer
    inputs = tokenizer(
        "A short sentence to attend over, a bit longer this time.", return_tensors="pt"
    ).to("cuda")
    seq_len = inputs["input_ids"].shape[1]
    wanted = torch.tensor([0, seq_len - 1])

    cfg = OnlinePassConfig(layers={0}, query_positions=wanted)
    op = OnlinePass(cfg)
    op.install(model)
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        op.uninstall(model)

    df = op.to_dataframe()
    assert set(df["position"].unique().tolist()) == {0, seq_len - 1}


def test_online_pass_matches_capture_plus_posthoc_on_same_input(qwen_model_and_tokenizer):
    """The online pass's per-row stats must match Phase 0's
    capture-then-compute path exactly on the same input and layer,
    since both ultimately call the same oracle_stats primitives."""
    from sparsesel.capture.attention_capture import AttentionCapture
    from sparsesel.capture.oracle_stats import causal_attention_weights, entropy

    model, tokenizer = qwen_model_and_tokenizer
    inputs = tokenizer("Compare two code paths for exact agreement here.", return_tensors="pt").to(
        "cuda"
    )
    seq_len = inputs["input_ids"].shape[1]
    query_positions = torch.tensor([seq_len - 1])

    cap = AttentionCapture(layers_to_capture={0})
    cap.install(model)
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        cap.uninstall(model)
    c = cap.layer_captures[0][0]
    q_sel = c.query[:, :, query_positions, :]
    weights_captured = causal_attention_weights(q_sel, c.key, query_positions)
    entropy_captured = entropy(weights_captured)[0, :, 0]

    cfg = OnlinePassConfig(layers={0}, query_positions=query_positions)
    op = OnlinePass(cfg)
    op.install(model)
    try:
        with torch.no_grad():
            model(**inputs)
    finally:
        op.uninstall(model)
    df = op.to_dataframe()

    for h in range(entropy_captured.shape[0]):
        row = df[(df["head"] == h) & (df["position"] == seq_len - 1)]
        assert len(row) == 1
        assert abs(row.iloc[0]["entropy"] - entropy_captured[h].item()) < 1e-3
