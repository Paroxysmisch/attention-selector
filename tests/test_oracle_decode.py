"""Tests for the batched paired-seeded decode loop (§5.1.2b).

GPU-only: this module's whole point is running the real oracle engine
through a real batched, left-padded generation, which isn't
meaningfully testable without a real model.
"""

from __future__ import annotations

import pytest
import torch

from sparsesel.analysis.phase1.oracle_decode import batched_oracle_generate, decode_sample
from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig
from sparsesel.analysis.phase1.paired_sampling import PairedSamplingConfig

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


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


# deliberately very different lengths, so left-padding is substantial
# for the shorter one -- this is exactly the scenario that would have
# silently corrupted results before the padding fix.
_SHORT_PROMPT = "What is 2 + 2?"
_LONG_PROMPT = (
    "Consider the following problem carefully and show your reasoning "
    "step by step before giving a final numeric answer: what is the sum "
    "of the first twenty positive integers, and why?"
)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_batched_oracle_generate_dense_matches_unbatched_single_sequence(
    qwen_model_and_tokenizer,
):
    """The short prompt, batched alongside a much longer one (so it's
    heavily left-padded), run fully dense (oracle_config=None) must
    produce the exact same tokens as running it alone, unpadded, with
    the same seed -- confirms padding never leaks into the dense path
    via attention_mask handling."""
    model, tokenizer = qwen_model_and_tokenizer

    batched = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_SHORT_PROMPT, _LONG_PROMPT],
        problem_ids=["short", "long"],
        sample_index=0,
        max_new_tokens=12,
        oracle_config=None,
    )
    solo = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_SHORT_PROMPT],
        problem_ids=["short"],
        sample_index=0,
        max_new_tokens=12,
        oracle_config=None,
    )
    assert batched[0].output_ids == solo[0].output_ids


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_batched_oracle_generate_huge_budget_matches_dense_under_padding(
    qwen_model_and_tokenizer,
):
    """§4.1's "B=∞ equals dense" requirement, specifically under a
    padded batch -- the scenario the padding-aware fix exists for.
    A huge budget (effectively unlimited) through the oracle engine
    must match the no-engine dense path token-for-token, for the
    heavily-padded short sequence in the batch."""
    model, tokenizer = qwen_model_and_tokenizer

    dense = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_SHORT_PROMPT, _LONG_PROMPT],
        problem_ids=["short", "long"],
        sample_index=1,
        max_new_tokens=10,
        oracle_config=None,
    )
    oracle_dense = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_SHORT_PROMPT, _LONG_PROMPT],
        problem_ids=["short", "long"],
        sample_index=1,
        max_new_tokens=10,
        oracle_config=OracleMaskConfig(
            rule="topk", budget=1_000_000, granularity="per_kv_head", num_sink=128, num_local=128
        ),
    )
    assert dense[0].output_ids == oracle_dense[0].output_ids
    assert dense[1].output_ids == oracle_dense[1].output_ids


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_batched_oracle_generate_sparse_runs_and_decodes(qwen_model_and_tokenizer):
    model, tokenizer = qwen_model_and_tokenizer
    cfg = OracleMaskConfig(
        rule="topk", budget=32, granularity="per_kv_head", num_sink=8, num_local=8
    )
    samples = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_SHORT_PROMPT, _LONG_PROMPT],
        problem_ids=["short", "long"],
        sample_index=2,
        max_new_tokens=16,
        oracle_config=cfg,
        sampling_config=PairedSamplingConfig(),
    )
    assert len(samples) == 2
    for s in samples:
        assert len(s.output_ids) > 0
        text = decode_sample(tokenizer, s)
        assert isinstance(text, str) and len(text) > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_batched_oracle_generate_same_seed_same_problem_id_is_deterministic(
    qwen_model_and_tokenizer,
):
    model, tokenizer = qwen_model_and_tokenizer
    cfg = OracleMaskConfig(
        rule="topk", budget=32, granularity="per_kv_head", num_sink=8, num_local=8
    )
    a = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_LONG_PROMPT],
        problem_ids=["p0"],
        sample_index=0,
        max_new_tokens=10,
        oracle_config=cfg,
    )
    b = batched_oracle_generate(
        model,
        tokenizer,
        prompts=[_LONG_PROMPT],
        problem_ids=["p0"],
        sample_index=0,
        max_new_tokens=10,
        oracle_config=cfg,
    )
    assert a[0].output_ids == b[0].output_ids
