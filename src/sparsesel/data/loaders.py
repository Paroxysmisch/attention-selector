"""Loaders for the static HF datasets in configs/datasets.yaml (§4.3).

Each loader returns a list of {"prompt": str, "answer": str, "meta": dict}
items, normalizing field names across datasets.
"""

from __future__ import annotations

import random
import re
from typing import Any, cast

from datasets import load_dataset

_LETTERS = ["A", "B", "C", "D"]


def _extract_boxed(solution: str) -> str:
    match = re.search(r"\\boxed\{([^}]*)\}", solution)
    return match.group(1) if match else solution.strip()


def load_aime(hf_id: str, revision: str, num_items: int | None = None) -> list[dict[str, Any]]:
    ds = load_dataset(hf_id, split="test", revision=revision)
    items = []
    for row in ds:
        row = cast(dict[str, Any], row)
        items.append(
            {
                "prompt": row["problem"],
                "answer": _extract_boxed(row["solution"]),
                "meta": {"id": row.get("id"), "url": row.get("url")},
            }
        )
    return items[:num_items] if num_items else items


def load_math500(
    hf_id: str, revision: str, level_filter: int | None = None, num_items: int | None = None
) -> list[dict[str, Any]]:
    ds = load_dataset(hf_id, split="test", revision=revision)
    items = []
    for row in ds:
        row = cast(dict[str, Any], row)
        if level_filter is not None and row.get("level") != level_filter:
            continue
        items.append(
            {
                "prompt": row["problem"],
                "answer": row["answer"],
                "meta": {"subject": row.get("subject"), "level": row.get("level")},
            }
        )
    return items[:num_items] if num_items else items


def load_gpqa_diamond(
    hf_id: str, revision: str, num_items: int | None = None, seed: int = 0
) -> list[dict[str, Any]]:
    """Requires HF_TOKEN with accepted gated-dataset terms; raises if
    access fails -- callers should catch and record per docs/decisions.md.

    GPQA ships only raw question/correct/incorrect-answer fields, not a
    pre-formatted multiple-choice prompt -- builds one here (shuffling
    choices with a per-item, seed-derived RNG so letter position isn't
    correlated with correctness) and returns the gold letter as "answer".
    """
    ds = load_dataset(hf_id, "gpqa_diamond", split="train", revision=revision)
    items = []
    for i, row in enumerate(ds):
        row = cast(dict[str, Any], row)
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        order = list(range(4))
        random.Random(seed + i).shuffle(order)
        shuffled = [choices[j] for j in order]
        gold_letter = _LETTERS[order.index(0)]
        options_block = "\n".join(f"{_LETTERS[k]}) {c}" for k, c in enumerate(shuffled))
        prompt = (
            f"{row['Question']}\n\n{options_block}\n\nAnswer with the letter of the correct choice."
        )
        items.append(
            {
                "prompt": prompt,
                "answer": gold_letter,
                "meta": {
                    "subdomain": row.get("Subdomain"),
                    "options": dict(zip(_LETTERS, shuffled, strict=True)),
                },
            }
        )
    return items[:num_items] if num_items else items


def load_longbench_subset(
    hf_id: str, revision: str, subset: str, num_items: int | None = None
) -> list[dict[str, Any]]:
    ds = load_dataset(hf_id, subset, split="test", revision=revision)
    items = []
    for row in ds:
        row = cast(dict[str, Any], row)
        items.append(
            {
                "prompt": row["input"] + "\n\n" + row["context"],
                "answer": row["answers"][0] if row.get("answers") else "",
                "meta": {"length": row.get("length")},
            }
        )
    return items[:num_items] if num_items else items
