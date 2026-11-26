"""Native RULER task generators (§4.3), parameterized by tokenizer so each
context hits an exact token-length target. See docs/decisions.md for how
this differs from NVIDIA's official RULER scripts."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Any

from transformers import PreTrainedTokenizerBase

_FILLER_WORDS = [
    "mountain", "river", "signal", "quiet", "forest", "engine", "garden",
    "shadow", "bridge", "candle", "winter", "harbor", "velvet", "crystal",
    "thunder", "orchid", "compass", "lantern", "meadow", "horizon",
]  # fmt: skip


@dataclass
class RulerItem:
    task: str
    prompt: str
    answer: str
    target_tokens: int
    actual_tokens: int
    needle_positions: list[int]  # character offsets of needles within `prompt`


def _filler_sentence(rng: random.Random) -> str:
    words = rng.choices(_FILLER_WORDS, k=8)
    return " ".join(words) + "."


def _pad_to_token_count(
    tokenizer: PreTrainedTokenizerBase,
    header: str,
    needle_block: str,
    footer: str,
    target_tokens: int,
    rng: random.Random,
) -> tuple[str, int]:
    """Insert `needle_block` at a random position inside filler text so the
    whole prompt (header + filler + needle + filler + footer) is as close
    as possible to `target_tokens`, without exceeding it."""
    fixed_tokens = len(tokenizer.encode(header + needle_block + footer))
    filler_budget = max(0, target_tokens - fixed_tokens)

    filler_sentences = []
    token_count = 0
    while token_count < filler_budget:
        s = _filler_sentence(rng)
        filler_sentences.append(s)
        token_count += len(tokenizer.encode(s, add_special_tokens=False))

    split = rng.randint(0, len(filler_sentences))
    before = " ".join(filler_sentences[:split])
    after = " ".join(filler_sentences[split:])
    needle_pos = len(header) + len(before) + 1

    prompt = f"{header}{before} {needle_block} {after}{footer}"
    return prompt, needle_pos


def generate_multi_key_niah(
    tokenizer: PreTrainedTokenizerBase,
    target_tokens: int,
    num_keys: int,
    seed: int = 0,
) -> RulerItem:
    """Multiple key-value pairs hidden in filler text; the query asks for
    the value matching ONE specific key (the others are distractors)."""
    rng = random.Random(seed)
    header = "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
    keys = [f"{''.join(rng.choices(string.ascii_uppercase, k=6))}" for _ in range(num_keys)]
    values = [str(rng.randint(100000, 999999)) for _ in range(num_keys)]
    needle_block = " ".join(
        f"The special magic number for {k} is {v}." for k, v in zip(keys, values, strict=True)
    )
    query_key = keys[0]
    footer = (
        f"\n\nWhat is the special magic number for {query_key}? "
        f"The special magic number for {query_key} is "
    )

    prompt, needle_pos = _pad_to_token_count(
        tokenizer, header, needle_block, footer, target_tokens, rng
    )
    actual_tokens = len(tokenizer.encode(prompt))
    return RulerItem(
        task=f"niah_multikey_{num_keys}",
        prompt=prompt,
        answer=values[0],
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_positions=[needle_pos],
    )


def generate_multi_value_niah(
    tokenizer: PreTrainedTokenizerBase,
    target_tokens: int,
    num_values: int,
    seed: int = 0,
) -> RulerItem:
    """One key with multiple associated values; the query asks to retrieve
    ALL of them."""
    rng = random.Random(seed)
    header = "Some special magic numbers are hidden within the following text. Memorize them.\n\n"
    key = "".join(rng.choices(string.ascii_uppercase, k=6))
    values = [str(rng.randint(100000, 999999)) for _ in range(num_values)]
    needle_block = " ".join(f"One of the special magic numbers for {key} is {v}." for v in values)
    footer = f"\n\nWhat are all the special magic numbers for {key}? "

    prompt, needle_pos = _pad_to_token_count(
        tokenizer, header, needle_block, footer, target_tokens, rng
    )
    actual_tokens = len(tokenizer.encode(prompt))
    return RulerItem(
        task=f"niah_multivalue_{num_values}",
        prompt=prompt,
        answer=",".join(sorted(values)),
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_positions=[needle_pos],
    )


def generate_variable_tracking(
    tokenizer: PreTrainedTokenizerBase,
    target_tokens: int,
    num_chains: int = 1,
    chain_length: int = 4,
    seed: int = 0,
) -> RulerItem:
    """A chain of variable assignments (X1 = v, X2 = X1, X3 = X2, ...)
    hidden in filler text; the query asks for all variables equal to the
    original value."""
    rng = random.Random(seed)
    header = "Track the variable assignments in the following text.\n\n"
    value = str(rng.randint(100000, 999999))

    all_vars = []
    needle_lines = []
    for c in range(num_chains):
        var_names = [f"VAR_{c}_{i}" for i in range(chain_length)]
        all_vars.extend(var_names)
        needle_lines.append(f"{var_names[0]} = {value}")
        for i in range(1, chain_length):
            needle_lines.append(f"{var_names[i]} = {var_names[i - 1]}")
    needle_block = " ".join(needle_lines)
    tracked_vars = [f"VAR_{c}_{chain_length - 1}" for c in range(num_chains)]
    footer = f"\n\nFind all variables that are assigned the value {value}. Answer: "

    prompt, needle_pos = _pad_to_token_count(
        tokenizer, header, needle_block, footer, target_tokens, rng
    )
    actual_tokens = len(tokenizer.encode(prompt))
    return RulerItem(
        task="variable_tracking",
        prompt=prompt,
        answer=",".join(sorted(tracked_vars)),
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_positions=[needle_pos],
    )


def generate_common_word_extraction(
    tokenizer: PreTrainedTokenizerBase,
    target_tokens: int,
    seed: int = 0,
) -> RulerItem:
    """A word list where one word repeats far more often than the rest;
    the query asks to identify the most frequent word."""
    rng = random.Random(seed)
    header = "Below is a list of words.\n\n"
    common_word = "zephyr"
    rare_words = [f"word{i}" for i in range(50)]
    word_list = [common_word] * 20 + rng.choices(rare_words, k=100)
    rng.shuffle(word_list)
    needle_block = " ".join(word_list)
    footer = "\n\nWhich word appears most frequently in the list above? Answer: "

    prompt, needle_pos = _pad_to_token_count(
        tokenizer, header, needle_block, footer, target_tokens, rng
    )
    actual_tokens = len(tokenizer.encode(prompt))
    return RulerItem(
        task="common_word_extraction",
        prompt=prompt,
        answer=common_word,
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_positions=[needle_pos],
    )


def generate_qa(
    tokenizer: PreTrainedTokenizerBase,
    target_tokens: int,
    seed: int = 0,
) -> RulerItem:
    """A single factual statement hidden in filler text, followed by a
    direct question about it (RULER's 'QA' task simplified to a single
    synthetic fact rather than a real QA dataset passage)."""
    rng = random.Random(seed)
    header = "Read the following passage carefully.\n\n"
    person = "".join(rng.choices(string.ascii_uppercase, k=1)) + "".join(
        rng.choices(string.ascii_lowercase, k=7)
    )
    city = "".join(rng.choices(string.ascii_uppercase, k=1)) + "".join(
        rng.choices(string.ascii_lowercase, k=7)
    )
    needle_block = f"{person} lives in the city of {city}."
    footer = f"\n\nWhere does {person} live? Answer: "

    prompt, needle_pos = _pad_to_token_count(
        tokenizer, header, needle_block, footer, target_tokens, rng
    )
    actual_tokens = len(tokenizer.encode(prompt))
    return RulerItem(
        task="qa",
        prompt=prompt,
        answer=city,
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_positions=[needle_pos],
    )


GENERATORS: dict[str, Any] = {
    "niah_multikey_2": lambda tok, n, seed: generate_multi_key_niah(tok, n, 2, seed),
    "niah_multikey_3": lambda tok, n, seed: generate_multi_key_niah(tok, n, 3, seed),
    "niah_multivalue": lambda tok, n, seed: generate_multi_value_niah(tok, n, 4, seed),
    "variable_tracking": lambda tok, n, seed: generate_variable_tracking(tok, n, 2, 4, seed),
    "common_word_extraction": lambda tok, n, seed: generate_common_word_extraction(tok, n, seed),
    "qa": lambda tok, n, seed: generate_qa(tok, n, seed),
}


def score_ruler_item(item: RulerItem, model_output: str) -> bool:
    """Substring/exact-match scorer (§4.3 deviation from the official
    per-task scorer, see docs/decisions.md)."""
    answer_parts = item.answer.split(",")
    return all(part.strip().lower() in model_output.lower() for part in answer_parts)
