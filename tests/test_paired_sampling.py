"""Tests for the paired seeded sampler (§4.2): determinism, the
top-k/top-p filter, and the first-divergence helper."""

from __future__ import annotations

import torch

from sparsesel.analysis.phase1.paired_sampling import (
    PairedSamplingConfig,
    _top_k_top_p_filter,
    first_divergence_step,
    gumbel_sample_step,
    make_generator,
    seed_for,
)


def test_seed_for_is_deterministic_and_distinct():
    a1 = seed_for("aime_2025_03", 0)
    a2 = seed_for("aime_2025_03", 0)
    b = seed_for("aime_2025_03", 1)
    c = seed_for("aime_2025_04", 0)
    assert a1 == a2
    assert a1 != b
    assert a1 != c


def test_same_seed_same_logits_gives_same_token():
    config = PairedSamplingConfig(temperature=0.6, top_p=0.95, top_k=20)
    logits = torch.randn(1, 50)

    gen_a = make_generator("p1", 0)
    gen_b = make_generator("p1", 0)
    tok_a = gumbel_sample_step(logits, [gen_a], config)
    tok_b = gumbel_sample_step(logits, [gen_b], config)
    assert torch.equal(tok_a, tok_b)


def test_paired_streams_diverge_only_after_logits_differ():
    """Two configurations sharing (problem_id, sample_index) seeds must
    emit identical tokens while their logits agree, and may differ once
    logits diverge -- the core guarantee the paired sampler exists for."""
    torch.manual_seed(0)
    config = PairedSamplingConfig(temperature=0.6, top_p=0.95, top_k=20)
    vocab = 100
    shared_logits = [torch.randn(1, vocab) for _ in range(5)]

    gen_a = make_generator("probX", 2)
    gen_b = make_generator("probX", 2)

    tokens_a, tokens_b = [], []
    for logits in shared_logits:
        tokens_a.append(gumbel_sample_step(logits, [gen_a], config).item())
        tokens_b.append(gumbel_sample_step(logits, [gen_b], config).item())
    assert tokens_a == tokens_b  # identical logits at every step -> identical tokens

    # now diverge the logits at step 5 onward for stream b
    diverged_logits = [torch.randn(1, vocab) * 5 for _ in range(5)]
    tokens_a2, tokens_b2 = [], []
    for la, lb in zip(shared_logits, diverged_logits, strict=True):
        tokens_a2.append(gumbel_sample_step(la, [gen_a], config).item())
        tokens_b2.append(gumbel_sample_step(lb, [gen_b], config).item())
    # with very different logit scales, at least one step should now differ
    assert tokens_a2 != tokens_b2


def test_top_k_filter_keeps_only_k_finite():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    filtered = _top_k_top_p_filter(logits, top_k=2, top_p=1.0)
    finite = torch.isfinite(filtered)
    assert finite.sum().item() == 2
    assert finite[0, 0] and finite[0, 1]
    assert not finite[0, 2]


def test_top_p_filter_keeps_smallest_sufficient_prefix():
    # softmax([3,2,1,0]) is heavily concentrated on the first token
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    probs = torch.softmax(logits, dim=-1)
    top1_mass = probs[0, 0].item()

    filtered_tight = _top_k_top_p_filter(logits, top_k=0, top_p=top1_mass - 0.01)
    assert torch.isfinite(filtered_tight).sum().item() == 1  # only the top token survives

    filtered_loose = _top_k_top_p_filter(logits, top_k=0, top_p=0.999)
    assert torch.isfinite(filtered_loose).sum().item() >= 2


def test_greedy_top_k_1_always_picks_argmax():
    config = PairedSamplingConfig(temperature=1.0, top_p=1.0, top_k=1)
    logits = torch.tensor([[1.0, 5.0, 2.0, -1.0]])
    gen = make_generator("greedy", 0)
    tok = gumbel_sample_step(logits, [gen], config)
    assert tok.item() == 1  # index of the max logit


def test_first_divergence_step_detects_mismatch():
    a = torch.tensor([1, 2, 3, 4, 5])
    b = torch.tensor([1, 2, 9, 4, 5])
    assert first_divergence_step(a, b) == 2


def test_first_divergence_step_none_when_identical():
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([1, 2, 3])
    assert first_divergence_step(a, b) is None


def test_gumbel_max_approximates_softmax_distribution():
    """Statistical sanity check: unfiltered Gumbel-max sampling over many
    independent draws should approximate true multinomial(softmax(logits))
    sampling -- confirms the noise fix didn't just satisfy the other unit
    tests by coincidence."""
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    true_probs = torch.softmax(logits, dim=-1)[0]

    config = PairedSamplingConfig(temperature=1.0, top_p=1.0, top_k=0)
    counts = torch.zeros(4)
    n = 4000
    for i in range(n):
        gen = make_generator("dist_check", i)
        tok = gumbel_sample_step(logits, [gen], config)
        counts[int(tok.item())] += 1
    empirical = counts / n

    assert torch.allclose(empirical, true_probs, atol=0.03)
