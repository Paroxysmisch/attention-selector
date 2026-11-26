"""Phase-switch synthetic dataset (§4.3, new): a long document with a few
planted facts, a forcing task requiring a long derivation, and a final
question whose answer needs one planted fact. Records token positions of
facts and phase boundaries (end of prompt, end of thinking, answer start)
so later analyses can look at behaviour around phase switches."""

from __future__ import annotations

import random
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

_FILLER_TOPICS = [
    "the history of cartography", "deep-sea bioluminescence", "the physics of soap films",
    "the migration of monarch butterflies", "the economics of lighthouses",
    "the formation of sand dunes", "the acoustics of concert halls",
    "the chemistry of fermentation", "the geology of volcanic glass",
    "the architecture of medieval bridges",
]  # fmt: skip

_MATH_PROBLEMS = [
    (
        "Find the number of positive integers n <= 1000 such that n^2 + n + 1 is divisible by 7.",
        "143",
    ),
    (
        "A fair six-sided die is rolled 4 times. What is the probability that "
        "the sum of the rolls is exactly 12? Express as a fraction p/q and "
        "report p+q.",
        "146",
    ),
    (
        "How many ways can 8 distinct books be arranged on a shelf so that "
        "two specific books are never adjacent?",
        "30240",
    ),
]


@dataclass
class PhaseSwitchItem:
    prompt: str
    fact_key: str
    fact_value: str
    fact_char_position: int
    end_of_prompt_char_position: int
    derivation_problem: str
    derivation_answer: str
    final_question: str
    final_answer: str


def _filler_paragraph(rng: random.Random, topic: str) -> str:
    sentences = [
        f"Researchers have long studied {topic}, noting its subtle complexity.",
        f"Several models attempt to explain the key mechanisms behind {topic}.",
        f"A recent survey of {topic} highlighted open questions for future work.",
        f"The historical development of {topic} spans several centuries.",
    ]
    return " ".join(sentences)


def generate_phase_switch_item(
    tokenizer: PreTrainedTokenizerBase,
    target_prompt_tokens: int,
    seed: int = 0,
) -> PhaseSwitchItem:
    rng = random.Random(seed)
    fact_key = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=6))
    fact_value = str(rng.randint(1000, 9999))
    fact_sentence = f"Remember this: the access code for {fact_key} is {fact_value}."

    paragraphs = []
    token_count = 0
    header = "Read the following background material.\n\n"
    while token_count < target_prompt_tokens:
        topic = rng.choice(_FILLER_TOPICS)
        p = _filler_paragraph(rng, topic)
        paragraphs.append(p)
        token_count += len(tokenizer.encode(p, add_special_tokens=False))

    fact_para_idx = rng.randint(0, max(0, len(paragraphs) - 1))
    paragraphs.insert(fact_para_idx, fact_sentence)

    body = "\n\n".join(paragraphs)
    derivation_problem, derivation_answer = rng.choice(_MATH_PROBLEMS)

    derivation_block = (
        f"\n\nNow solve this problem, showing your reasoning step by step:\n"
        f"{derivation_problem}\n\n"
    )
    final_question = (
        f"After solving the problem above, recall the background material and "
        f"answer: what is the access code for {fact_key}?"
    )

    prompt = header + body + derivation_block + final_question
    fact_char_position = prompt.find(fact_sentence)
    end_of_prompt_char_position = len(prompt)

    return PhaseSwitchItem(
        prompt=prompt,
        fact_key=fact_key,
        fact_value=fact_value,
        fact_char_position=fact_char_position,
        end_of_prompt_char_position=end_of_prompt_char_position,
        derivation_problem=derivation_problem,
        derivation_answer=derivation_answer,
        final_question=final_question,
        final_answer=fact_value,
    )


def locate_phase_boundaries_in_tokens(
    tokenizer: PreTrainedTokenizerBase,
    item: PhaseSwitchItem,
    generated_text: str,
) -> dict[str, int]:
    """Given the generated completion text, locate (approximately) the
    end-of-thinking and answer-start token positions by searching for the
    `</think>` tag Qwen3/R1-style models emit, falling back to the
    midpoint of the generation if absent."""
    prompt_tokens = len(tokenizer.encode(item.prompt))
    think_close = generated_text.find("</think>")
    if think_close == -1:
        end_of_thinking_char = len(generated_text) // 2
    else:
        end_of_thinking_char = think_close + len("</think>")

    prefix_tokens = len(tokenizer.encode(generated_text[:end_of_thinking_char]))
    return {
        "end_of_prompt_token": prompt_tokens,
        "end_of_thinking_token": prompt_tokens + prefix_tokens,
        "answer_start_token": prompt_tokens + prefix_tokens,
    }
