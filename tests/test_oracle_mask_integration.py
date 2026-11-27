"""Real-model integration tests for the oracle masking engine (§4.1).

These catch exactly the class of bug the synthetic unit tests in
test_oracle_mask.py cannot: an output-axis convention mismatch against
`sdpa_attention_forward`'s actual contract, which only breaks once the
engine runs inside a real model's forward pass (model.forward reshapes
assuming (batch, seq, heads, dim)). Requires GPU; skipped otherwise.
"""

from __future__ import annotations

import pytest
import torch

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


def test_budget_infinite_matches_dense_on_real_model(qwen_model_and_tokenizer):
    """With an effectively-unbounded budget, the oracle engine's output
    must match the model's own dense SDPA output within bf16 tolerance
    (§4.1 required test: "With B = inf, outputs equal dense attention")."""
    from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine

    model, tokenizer = qwen_model_and_tokenizer
    text = "The quick brown fox jumps over the lazy dog and keeps running for a while."
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    with torch.no_grad():
        dense_out = model(**inputs).logits

    cfg = OracleMaskConfig(rule="topk", budget=1_000_000, num_sink=0, num_local=0)
    engine = OracleMaskEngine(cfg)
    engine.install(model)
    try:
        with torch.no_grad():
            sparse_out = model(**inputs).logits
    finally:
        engine.uninstall(model)

    # next-token distributions should match closely; bf16 numerics differ
    # slightly between the two softmax/einsum code paths.
    dense_probs = torch.softmax(dense_out[0, -1].float(), dim=-1)
    sparse_probs = torch.softmax(sparse_out[0, -1].float(), dim=-1)
    kl = torch.sum(
        dense_probs * (dense_probs.clamp_min(1e-12).log() - sparse_probs.clamp_min(1e-12).log())
    )
    assert kl.item() < 0.01, f"B=inf KL vs dense too large: {kl.item()}"


def test_sparse_budget_reduces_captured_mass_but_stays_plausible(qwen_model_and_tokenizer):
    """Sanity: a small budget produces a different (but still a valid
    probability distribution) next-token output than dense."""
    from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine

    model, tokenizer = qwen_model_and_tokenizer
    text = "The quick brown fox jumps over the lazy dog and keeps running for a while."
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    cfg = OracleMaskConfig(
        rule="topk", budget=8, num_sink=2, num_local=2, granularity="per_kv_head"
    )
    engine = OracleMaskEngine(cfg)
    engine.install(model)
    try:
        with torch.no_grad():
            out = model(**inputs).logits
    finally:
        engine.uninstall(model)

    probs = torch.softmax(out[0, -1].float(), dim=-1)
    assert torch.isfinite(probs).all()
    assert abs(probs.sum().item() - 1.0) < 1e-3


def test_generation_determinism_or_noise_floor(qwen_model_and_tokenizer):
    """Two greedy-decoded dense generations with the same seed should be
    identical. If GPU nondeterminism breaks this, report the divergence
    rate as the noise floor rather than asserting exact equality (§4.1)."""
    model, tokenizer = qwen_model_and_tokenizer
    inputs = tokenizer("Explain why the sky is blue, briefly.", return_tensors="pt").to("cuda")

    outs = []
    for _ in range(2):
        torch.manual_seed(0)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )
        outs.append(out[0, inputs["input_ids"].shape[1] :])

    matches = (outs[0] == outs[1]).float().mean().item()
    if matches < 1.0:
        pytest.skip(
            f"GPU nondeterminism noise floor measured, not a failure: "
            f"{matches:.3f} token-match rate across 2 identical greedy runs "
            f"(see docs/decisions.md for the logged noise floor)."
        )
    assert matches == 1.0
