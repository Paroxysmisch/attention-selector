"""Paired, seeded sampling for free-running comparisons (Phase 1 §4.2).

Each sequence gets its own `torch.Generator`, seeded deterministically
from `(problem_id, sample_index)`. Gumbel noise is drawn per decode step
from that generator (Gumbel-max sampling: `argmax(logits/T + gumbel)` is
exactly equivalent to multinomial sampling from `softmax(logits/T)`, but
lets two configurations draw the *same* noise and hence emit identical
tokens until their filtered logits differ enough to flip the argmax).

Sampling settings: Qwen3's model card recommends thinking-mode decoding
at temperature 0.6, top-p 0.95, top-k 20 -- already recorded in Phase 0's
`configs/models.yaml` (`qwen3_1_7b`/`qwen3_8b`, `thinking_mode: true`)
after being checked against the model card then; reused here rather than
re-verified from scratch, per the brief's "verify these" instruction
being already satisfied in Phase 0.

Batching: the model forward is batched as usual; only the noise draw is
necessarily per-sequence (one `torch.Generator` can't vectorize across
independent seeded streams), so the per-step overhead is a short Python
loop filling a `(batch,)`-shaped noise tensor from `vocab_size`
host-side draws -- negligible next to the forward pass itself.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class PairedSamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


def seed_for(problem_id: str, sample_index: int) -> int:
    """Deterministic 32-bit seed from (problem_id, sample_index), stable
    across processes/machines (unlike Python's salted `hash()`)."""
    key = f"{problem_id}::{sample_index}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "big")


def make_generator(problem_id: str, sample_index: int, device: str = "cpu") -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_for(problem_id, sample_index))
    return gen


def _top_k_top_p_filter(logits: Tensor, top_k: int, top_p: float) -> Tensor:
    """Set filtered-out logits to -inf, in place of the usual re-normalize-
    then-sample step -- Gumbel-max on the filtered logits is equivalent."""
    logits = logits.clone()
    if top_k > 0 and top_k < logits.shape[-1]:
        kth_val = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = torch.where(logits < kth_val, torch.full_like(logits, float("-inf")), logits)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        # keep the smallest prefix whose cumulative mass >= top_p: a token
        # is removed iff the cumulative mass *strictly before* it already
        # exceeded top_p. Shift the raw "cumulative so far exceeds" mask
        # first, THEN force-keep index 0 -- doing it in the other order
        # (as an earlier version of this code did) makes the shift read
        # back an already-zeroed value and silently disables the filter.
        remove = cum > top_p
        remove_shifted = torch.zeros_like(remove)
        remove_shifted[..., 1:] = remove[..., :-1]
        remove_shifted[..., 0] = False  # always keep the single most-likely token
        sorted_logits = sorted_logits.masked_fill(remove_shifted, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return logits


def gumbel_sample_step(
    logits: Tensor,
    generators: list[torch.Generator],
    config: PairedSamplingConfig,
) -> Tensor:
    """One decode step for a batch of sequences, each with its own
    generator. `logits`: (batch, vocab_size), unfiltered, pre-temperature.
    Returns (batch,) sampled token ids.

    Two calls with the same `logits` and generators in the same RNG state
    produce the same token; two configurations with the same
    (problem_id, sample_index) seed and identical logits up to this step
    therefore emit identical tokens, by construction.
    """
    batch, vocab = logits.shape
    device = logits.device
    scaled = logits.float() / max(config.temperature, 1e-6)
    filtered = _top_k_top_p_filter(scaled, config.top_k, config.top_p)

    noise = torch.empty(batch, vocab, device=device)
    for i, gen in enumerate(generators):
        u = torch.rand(vocab, generator=gen, device=gen.device).to(device)
        # Gumbel noise = -log(-log(u)); each inner negation must be fully
        # evaluated before clamping, or clamp_min(eps) on a value that's
        # already negative silently corrupts it (`-x.clamp_min(eps)` binds
        # as `-(x.clamp_min(eps))`, not `(-x).clamp_min(eps)`).
        neg_log_u = (-torch.log(u.clamp_min(1e-20))).clamp_min(1e-20)
        noise[i] = -torch.log(neg_log_u)

    return torch.argmax(filtered + noise, dim=-1)


def first_divergence_step(tokens_a: Tensor, tokens_b: Tensor) -> int | None:
    """Index of the first position where two token sequences differ, or
    None if they are identical over their shared length."""
    n = min(tokens_a.shape[-1], tokens_b.shape[-1])
    mismatch = (tokens_a[..., :n] != tokens_b[..., :n]).nonzero(as_tuple=True)[-1]
    if mismatch.numel() == 0:
        return None
    return int(mismatch.min().item())
