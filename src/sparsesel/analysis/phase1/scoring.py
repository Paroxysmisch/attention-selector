"""Answer extraction and correctness scoring for test 1.2b's pass@1
metric (§5.1.2 free-running confirmation).

AIME answers are integers 0-999; GPQA answers are a multiple-choice
letter (A-D, per `data/loaders.py::load_gpqa_diamond`'s shuffled
options). Both tasks' Qwen3 completions, in thinking mode, typically
state the final answer in a `\\boxed{...}` (AIME, matching the
dataset's own solution format) or an explicit "answer is/answer: X"
statement near the end -- extraction tries the most reliable pattern
first and falls back progressively, never guessing from the middle of
a derivation.
"""

from __future__ import annotations

import re

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_GPQA_ANSWER_RE = re.compile(r"answer\s*(?:is|:)\s*\(?([A-D])\)?", re.IGNORECASE)
_LAST_INT_RE = re.compile(r"-?\d+")


def extract_aime_answer(completion: str) -> str | None:
    """Last `\\boxed{...}` in the completion (models sometimes box
    intermediate results earlier in the derivation; the final one is
    the one that matters), falling back to the last standalone integer
    if no box is present."""
    boxed = _BOXED_RE.findall(completion)
    if boxed:
        digits = re.search(r"-?\d+", boxed[-1])
        if digits:
            return digits.group(0)
    ints = _LAST_INT_RE.findall(completion)
    return ints[-1] if ints else None


def extract_gpqa_answer(completion: str) -> str | None:
    """Last "answer is/: X" statement, falling back to the letter
    inside the last `\\boxed{...}` if present."""
    matches = _GPQA_ANSWER_RE.findall(completion)
    if matches:
        return matches[-1].upper()
    boxed = _BOXED_RE.findall(completion)
    if boxed:
        letter = re.search(r"[A-D]", boxed[-1], re.IGNORECASE)
        if letter:
            return letter.group(0).upper()
    return None


def _normalize_int(s: str) -> int | None:
    try:
        return int(s.strip())
    except ValueError:
        return None


def is_correct_aime(completion: str, gold: str) -> bool:
    pred = extract_aime_answer(completion)
    if pred is None:
        return False
    pred_i, gold_i = _normalize_int(pred), _normalize_int(gold)
    if pred_i is None or gold_i is None:
        return pred.strip() == gold.strip()
    return pred_i == gold_i


def is_correct_gpqa(completion: str, gold: str) -> bool:
    pred = extract_gpqa_answer(completion)
    if pred is None:
        return False
    return pred.strip().upper() == gold.strip().upper()


def score_completion(completion: str, gold: str, dataset: str) -> bool:
    if dataset == "aime":
        return is_correct_aime(completion, gold)
    if dataset == "gpqa":
        return is_correct_gpqa(completion, gold)
    raise ValueError(f"no scorer registered for dataset={dataset!r}")
