"""Tests for the phase-switch and multi-turn synthetic generators (§4.3)."""

from __future__ import annotations

import pytest

from sparsesel.data.multiturn import generate_multiturn_item, render_prompt
from sparsesel.data.phase_switch import generate_phase_switch_item


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")


def test_phase_switch_fact_is_locatable(tokenizer):
    item = generate_phase_switch_item(tokenizer, target_prompt_tokens=512, seed=0)
    assert item.fact_char_position >= 0
    snippet = item.prompt[item.fact_char_position : item.fact_char_position + 60]
    assert item.fact_key in snippet
    assert item.fact_value in snippet
    assert item.final_answer == item.fact_value


def test_phase_switch_derivation_problem_is_distinct_from_fact(tokenizer):
    item = generate_phase_switch_item(tokenizer, target_prompt_tokens=512, seed=1)
    assert item.derivation_problem not in item.prompt[: item.fact_char_position]


def test_multiturn_fact_recoverable_at_query_turn():
    item = generate_multiturn_item(num_filler_turns=4, seed=0)
    assert item.fact_turn_index == 0
    assert item.query_turn_index == len(item.turns) - 1
    assert item.fact_value in item.turns[item.fact_turn_index][0]
    assert item.final_answer == item.fact_value


def test_multiturn_render_prompt_excludes_final_answer():
    item = generate_multiturn_item(num_filler_turns=2, seed=2)
    prompt = render_prompt(item)
    assert prompt.endswith("Assistant:")
    assert item.final_question in prompt


def test_multiturn_boundaries_are_monotonic():
    item = generate_multiturn_item(num_filler_turns=3, seed=3)
    assert item.turn_char_boundaries == sorted(item.turn_char_boundaries)
    assert len(item.turn_char_boundaries) == len(item.turns)
