"""Tests for test 1.2b's answer scoring (§5.1.2 pass@1 metric)."""

from __future__ import annotations

from sparsesel.analysis.phase1.scoring import (
    extract_aime_answer,
    extract_gpqa_answer,
    is_correct_aime,
    is_correct_gpqa,
    score_completion,
)


def test_extract_aime_answer_boxed():
    assert extract_aime_answer("Working through it... \\boxed{143}") == "143"


def test_extract_aime_answer_last_boxed_wins():
    text = "First guess \\boxed{99}, but actually \\boxed{143}."
    assert extract_aime_answer(text) == "143"


def test_extract_aime_answer_fallback_to_last_int():
    assert extract_aime_answer("After much work, the answer is 143.") == "143"


def test_extract_aime_answer_none_when_no_number():
    assert extract_aime_answer("I am not sure.") is None


def test_extract_gpqa_answer_explicit_statement():
    assert extract_gpqa_answer("The answer is B.") == "B"
    assert extract_gpqa_answer("Answer: C") == "C"


def test_extract_gpqa_answer_boxed_fallback():
    assert extract_gpqa_answer("Final: \\boxed{D}") == "D"


def test_is_correct_aime_handles_whitespace_and_leading_zeros():
    assert is_correct_aime("\\boxed{007}", "7")
    assert not is_correct_aime("\\boxed{8}", "7")


def test_is_correct_gpqa_case_insensitive():
    assert is_correct_gpqa("The answer is b.", "B")
    assert not is_correct_gpqa("The answer is A.", "B")


def test_score_completion_dispatches_by_dataset():
    assert score_completion("\\boxed{42}", "42", "aime")
    assert score_completion("Answer: A", "A", "gpqa")


def test_score_completion_unknown_dataset_raises():
    try:
        score_completion("x", "y", "ruler")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown dataset")
