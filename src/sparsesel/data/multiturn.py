"""Multi-turn synthetic dataset (§4.3, new): long conversations where a
later turn depends on a detail stated in an early turn. Records turn
boundaries (character offsets) so later analyses can study behaviour
across turn switches."""

from __future__ import annotations

import random
from dataclasses import dataclass

_TOPICS = [
    ("favorite color", ["teal", "crimson", "amber", "indigo"]),
    ("hometown", ["Riverdale", "Millbrook", "Fairview", "Lakeside"]),
    ("pet's name", ["Biscuit", "Nimbus", "Juniper", "Pepper"]),
    ("lucky number", ["7", "13", "42", "21"]),
]

_FILLER_TURNS = [
    (
        "What's a good book to read this weekend?",
        "Try a mystery novel or a short story collection.",
    ),
    (
        "Can you explain how clouds form?",
        "Clouds form when water vapor condenses around tiny particles in the air.",
    ),
    (
        "What's a healthy breakfast idea?",
        "Oatmeal with fruit and nuts is a filling, healthy choice.",
    ),
    (
        "How do I improve my typing speed?",
        "Practice regularly with structured typing drills and focus on accuracy first.",
    ),
    (
        "What's the difference between a crocodile and an alligator?",
        "Alligators have a U-shaped snout; crocodiles have a V-shaped one.",
    ),
]


@dataclass
class MultiTurnItem:
    turns: list[tuple[str, str]]  # (user, assistant) pairs
    fact_topic: str
    fact_value: str
    fact_turn_index: int
    query_turn_index: int
    final_question: str
    final_answer: str
    turn_char_boundaries: list[int]  # char offset where each turn starts in the flattened text


def generate_multiturn_item(
    num_filler_turns: int,
    seed: int = 0,
) -> MultiTurnItem:
    rng = random.Random(seed)
    topic, values = rng.choice(_TOPICS)
    value = rng.choice(values)

    fact_turn_index = 0
    fact_user = f"Just so you remember: my {topic} is {value}."
    fact_assistant = f"Got it, I'll remember that your {topic} is {value}."

    turns: list[tuple[str, str]] = [(fact_user, fact_assistant)]
    filler = rng.sample(_FILLER_TURNS, k=min(num_filler_turns, len(_FILLER_TURNS)))
    while len(filler) < num_filler_turns:
        filler.append(rng.choice(_FILLER_TURNS))
    turns.extend(filler)

    final_question = f"By the way, what did I say my {topic} was?"
    turns.append((final_question, ""))  # assistant turn left for the model to generate
    query_turn_index = len(turns) - 1

    flattened = []
    boundaries = []
    offset = 0
    for user, assistant in turns:
        boundaries.append(offset)
        block = f"User: {user}\nAssistant: {assistant}\n"
        flattened.append(block)
        offset += len(block)

    return MultiTurnItem(
        turns=turns,
        fact_topic=topic,
        fact_value=value,
        fact_turn_index=fact_turn_index,
        query_turn_index=query_turn_index,
        final_question=final_question,
        final_answer=value,
        turn_char_boundaries=boundaries,
    )


def render_prompt(item: MultiTurnItem) -> str:
    """Render all turns up to (excluding) the final query's assistant
    response as a single prompt string."""
    lines = []
    for user, assistant in item.turns[:-1]:
        lines.append(f"User: {user}")
        lines.append(f"Assistant: {assistant}")
    lines.append(f"User: {item.final_question}")
    lines.append("Assistant:")
    return "\n".join(lines)
