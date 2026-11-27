"""Unit tests for oracle attention statistics against a brute-force
reference on small random tensors, including causal masking and GQA (§4.2)."""

from __future__ import annotations

import torch

from sparsesel.capture.oracle_stats import (
    causal_attention_weights,
    entropy,
    local_window_mass,
    log_sum_exp_denominator,
    prompt_vs_generated_mass,
    sink_mass,
    tokens_to_mass,
    tokens_to_mass_extra,
)

torch.manual_seed(0)


def _brute_force_weights(q, k, num_q_heads, query_positions):
    """Reference implementation: explicit python loops, no vectorized masking."""
    batch, _, num_queries, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    kv_len = k.shape[2]
    out = torch.zeros(batch, num_q_heads, num_queries, kv_len)
    scale = 1.0 / (head_dim**0.5)
    for b in range(batch):
        for h in range(num_q_heads):
            kv_h = h // group_size
            for qi in range(num_queries):
                pos = query_positions[qi].item()
                scores = []
                for ki in range(kv_len):
                    if ki > pos:
                        scores.append(float("-inf"))
                    else:
                        s = (q[b, h, qi].double() @ k[b, kv_h, ki].double()).item() * scale
                        scores.append(s)
                scores_t = torch.tensor(scores, dtype=torch.float64)
                weights = torch.softmax(scores_t, dim=-1)
                out[b, h, qi] = weights.float()
    return out


def test_causal_attention_weights_matches_brute_force_gqa():
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 2, 4, 2, 10, 8
    q_full = torch.randn(batch, num_q_heads, kv_len, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    query_positions = torch.tensor([0, 3, 9])
    q = q_full[:, :, query_positions, :]

    weights = causal_attention_weights(q, k, query_positions)
    ref = _brute_force_weights(q, k, num_q_heads, query_positions)

    assert torch.allclose(weights, ref, atol=1e-5, rtol=1e-4)
    # each row sums to 1
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-5)


def test_causal_masking_blocks_future_keys():
    batch, num_heads, kv_len, head_dim = 1, 1, 5, 4
    q = torch.randn(batch, num_heads, 1, head_dim)
    k = torch.randn(batch, num_heads, kv_len, head_dim)
    query_positions = torch.tensor([1])  # can only see keys 0, 1
    weights = causal_attention_weights(q, k, query_positions)
    assert torch.all(weights[..., 2:] == 0)
    assert weights[..., :2].sum().item() > 0.999


def test_tokens_to_mass_simple_distribution():
    weights = torch.tensor([[0.5, 0.3, 0.1, 0.1]])
    result = tokens_to_mass(weights, [0.5, 0.8, 0.9, 1.0])
    assert result[0.5].item() == 1  # top-1 token already has 0.5
    assert result[0.8].item() == 2  # top-2 tokens have 0.8
    assert result[0.9].item() == 3
    assert result[1.0].item() == 4


def test_entropy_matches_definition():
    weights = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    h = entropy(weights)
    expected = -4 * 0.25 * torch.log(torch.tensor(0.25))
    assert torch.allclose(h, expected.unsqueeze(0), atol=1e-5)

    one_hot = torch.tensor([[1.0, 0.0, 0.0]])
    h_onehot = entropy(one_hot)
    assert h_onehot.item() < 1e-6


def test_logsumexp_matches_manual_computation():
    batch, num_heads, kv_len, head_dim = 1, 1, 6, 4
    q = torch.randn(batch, num_heads, 1, head_dim)
    k = torch.randn(batch, num_heads, kv_len, head_dim)
    query_positions = torch.tensor([3])

    lse = log_sum_exp_denominator(q, k, query_positions)

    scale = 1.0 / (head_dim**0.5)
    scores = []
    for ki in range(kv_len):
        if ki > 3:
            continue
        s = (q[0, 0, 0].double() @ k[0, 0, ki].double()).item() * scale
        scores.append(s)
    expected = torch.logsumexp(torch.tensor(scores, dtype=torch.float64), dim=0)
    assert abs(lse.item() - expected.item()) < 1e-4


def test_sink_mass_sums_first_n():
    weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    assert torch.allclose(sink_mass(weights, num_sink=2), torch.tensor([0.7]))
    assert torch.allclose(sink_mass(weights, num_sink=100), torch.tensor([1.0]))


def test_local_window_mass_excludes_outside_window():
    # weights over 6 keys, query at position 5, window=2 -> keys {4, 5}
    weights = torch.zeros(1, 1, 1, 6)
    weights[0, 0, 0] = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.3, 0.3])
    query_positions = torch.tensor([5])
    mass = local_window_mass(weights, query_positions, window=2)
    assert torch.allclose(mass, torch.tensor([[[0.6]]]))


def test_prompt_vs_generated_mass_partitions_correctly():
    weights = torch.tensor([[[[0.1, 0.2, 0.3, 0.4]]]])  # prompt_len=2
    prompt_mass, gen_mass = prompt_vs_generated_mass(weights, prompt_len=2)
    assert torch.allclose(prompt_mass, torch.tensor([[[0.3]]]))
    assert torch.allclose(gen_mass, torch.tensor([[[0.7]]]))
    assert torch.allclose(prompt_mass + gen_mass, torch.tensor([[[1.0]]]))


def _brute_force_tokens_to_mass_extra(weights, query_positions, thresholds, num_sink, num_local):
    batch, num_heads, num_q, kv_len = weights.shape
    out = {p: torch.zeros(batch, num_heads, num_q, dtype=torch.long) for p in thresholds}
    for b in range(batch):
        for h in range(num_heads):
            for qi in range(num_q):
                pos = int(query_positions[qi].item())
                fixed = set(range(min(num_sink, kv_len))) | set(
                    range(max(0, pos - num_local + 1), pos + 1)
                )
                fixed = {s for s in fixed if s < kv_len}
                fixed_mass = sum(weights[b, h, qi, s].item() for s in fixed)
                extra = sorted(
                    (weights[b, h, qi, s].item() for s in range(kv_len) if s not in fixed),
                    reverse=True,
                )
                for p in thresholds:
                    if fixed_mass >= p:
                        out[p][b, h, qi] = 0
                        continue
                    cum = fixed_mass
                    count = 0
                    for w in extra:
                        cum += w
                        count += 1
                        if cum >= p:
                            break
                    out[p][b, h, qi] = count
    return out


def test_tokens_to_mass_extra_matches_brute_force():
    torch.manual_seed(5)
    batch, num_heads, num_q, kv_len = 1, 2, 3, 12
    weights = torch.rand(batch, num_heads, num_q, kv_len)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    query_positions = torch.tensor([5, 8, 11])
    thresholds = [0.5, 0.9]

    got = tokens_to_mass_extra(weights, query_positions, thresholds, num_sink=2, num_local=3)
    expected = _brute_force_tokens_to_mass_extra(weights, query_positions, thresholds, 2, 3)
    for p in thresholds:
        assert torch.equal(got[p], expected[p])


def test_tokens_to_mass_extra_zero_when_sink_local_already_sufficient():
    weights = torch.zeros(1, 1, 1, 10)
    weights[0, 0, 0] = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
    query_positions = torch.tensor([9])
    # sink=1 (token 0) + local=1 (token 9) already capture 1.0 of the mass
    got = tokens_to_mass_extra(weights, query_positions, [0.9], num_sink=1, num_local=1)
    assert got[0.9].item() == 0
