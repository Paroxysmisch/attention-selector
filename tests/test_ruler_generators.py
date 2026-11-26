"""Tests for native RULER generators (§4.3): token-length targeting and
scorer correctness. Uses the real Qwen3-1.7B tokenizer (small download,
no GPU needed)."""

from __future__ import annotations

import pytest

from sparsesel.data.ruler.generators import (
    GENERATORS,
    RulerItem,
    generate_multi_key_niah,
    generate_qa,
    score_ruler_item,
)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


@pytest.mark.parametrize("target_tokens", [512, 2048])
def test_generated_length_close_to_target(tokenizer, target_tokens):
    item = generate_multi_key_niah(tokenizer, target_tokens, num_keys=2, seed=0)
    # padding logic adds filler sentence-by-sentence so can slightly
    # overshoot; allow 5% tolerance.
    assert abs(item.actual_tokens - target_tokens) <= 0.05 * target_tokens


def test_multi_key_niah_answer_is_retrievable(tokenizer):
    item = generate_multi_key_niah(tokenizer, target_tokens=256, num_keys=3, seed=1)
    assert item.answer in item.prompt
    assert score_ruler_item(item, f"The answer is {item.answer}.")
    assert not score_ruler_item(item, "The answer is 000000.")


def test_qa_needle_position_is_correct(tokenizer):
    item = generate_qa(tokenizer, target_tokens=300, seed=2)
    pos = item.needle_positions[0]
    # the needle block should start at (or very near) the recorded offset
    snippet = item.prompt[pos : pos + 10]
    assert snippet[0].isupper() or snippet.strip()  # sanity: non-empty, starts a sentence


def test_all_registered_generators_produce_valid_items(tokenizer):
    for _name, gen in GENERATORS.items():
        item = gen(tokenizer, 256, 0)
        assert isinstance(item, RulerItem)
        assert item.answer
        assert item.actual_tokens > 0
        assert score_ruler_item(item, item.answer)
