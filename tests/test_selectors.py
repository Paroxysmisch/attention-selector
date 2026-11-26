"""Unit tests for native selectors (§4.2/§4.6): oracle top-k, oracle
top-p, sink+local, random, Quest -- including Quest's page min/max bounds
against a brute-force reference, and causal-masking/GQA correctness."""

from __future__ import annotations

import torch

from sparsesel.selectors.native import OracleTopK, OracleTopP, Quest, RandomSelector, SinkLocal

torch.manual_seed(0)


def _make_qkv(batch=1, num_q_heads=4, num_kv_heads=2, kv_len=20, head_dim=8):
    q = torch.randn(batch, num_q_heads, kv_len, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    v = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    return q, k, v


def _brute_force_topk(q, k, num_q_heads, query_positions, budget):
    """Reference top-k via explicit python loop over causal scores."""
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    batch = q.shape[0]
    head_dim = q.shape[-1]
    scale = 1.0 / (head_dim**0.5)
    result = torch.full((batch, num_q_heads, len(query_positions), budget), -1, dtype=torch.long)
    for b in range(batch):
        for h in range(num_q_heads):
            kv_h = h // group_size
            for qi, pos in enumerate(query_positions.tolist()):
                scores = [
                    (q[b, h, qi].double() @ k[b, kv_h, ki].double()).item() * scale
                    for ki in range(pos + 1)
                ]
                order = sorted(range(len(scores)), key=lambda i: -scores[i])
                top = order[:budget]
                result[b, h, qi, : len(top)] = torch.tensor(top)
    return result


def test_oracle_topk_matches_brute_force():
    q_full, k, v = _make_qkv(kv_len=12)
    query_positions = torch.tensor([3, 7, 11])
    q = q_full[:, :, query_positions, :]
    budget = 4

    sel = OracleTopK()
    result = sel.select(q, k, v, budget, query_positions)
    ref = _brute_force_topk(q, k, q.shape[1], query_positions, budget)

    # compare as sets per row since ties could reorder equal scores (unlikely with random floats)
    for b in range(result.indices.shape[0]):
        for h in range(result.indices.shape[1]):
            for qi in range(result.indices.shape[2]):
                got = set(result.indices[b, h, qi].tolist()) - {-1}
                exp = set(ref[b, h, qi].tolist()) - {-1}
                assert got == exp, f"b={b} h={h} qi={qi}: got {got} expected {exp}"


def test_oracle_topk_never_selects_future_positions():
    q_full, k, v = _make_qkv(kv_len=10)
    query_positions = torch.tensor([2, 5])
    q = q_full[:, :, query_positions, :]
    sel = OracleTopK()
    result = sel.select(q, k, v, budget=8, query_positions=query_positions)
    for qi, pos in enumerate(query_positions.tolist()):
        selected = result.indices[:, :, qi, :]
        valid = selected[selected >= 0]
        assert torch.all(valid <= pos)


def test_oracle_topk_budget_exceeds_visible_tokens_pads_with_minus_one():
    q_full, k, v = _make_qkv(kv_len=10)
    query_positions = torch.tensor([1])  # only 2 tokens visible (0, 1)
    q = q_full[:, :, query_positions, :]
    sel = OracleTopK()
    result = sel.select(q, k, v, budget=5, query_positions=query_positions)
    selected = result.indices[0, 0, 0]
    assert (selected == -1).sum().item() == 3
    assert set(selected[selected >= 0].tolist()) == {0, 1}


def test_oracle_topp_covers_at_least_p_mass_or_hits_budget():
    q_full, k, v = _make_qkv(kv_len=15)
    query_positions = torch.tensor([10])
    q = q_full[:, :, query_positions, :]
    sel = OracleTopP(p=0.9)
    budget = 20
    result = sel.select(q, k, v, budget, query_positions)

    from sparsesel.selectors.native import _causal_scores

    scores = _causal_scores(q, k, query_positions)
    weights = torch.softmax(scores, dim=-1)
    for b in range(1):
        for h in range(weights.shape[1]):
            selected = result.indices[b, h, 0]
            valid = selected[selected >= 0]
            mass = weights[b, h, 0, valid].sum().item()
            assert mass >= 0.9 - 1e-4


def test_sink_local_includes_sink_and_recent_window():
    q_full, k, v = _make_qkv(kv_len=20)
    query_positions = torch.tensor([19])
    q = q_full[:, :, query_positions, :]
    sel = SinkLocal(num_sink=3, window=4)
    result = sel.select(q, k, v, budget=10, query_positions=query_positions)
    selected = set(result.indices[0, 0, 0].tolist()) - {-1}
    assert {0, 1, 2}.issubset(selected)  # sink
    assert {16, 17, 18, 19}.issubset(selected)  # local window


def test_random_selector_never_selects_future_or_duplicates():
    q_full, k, v = _make_qkv(kv_len=30)
    query_positions = torch.tensor([5, 25])
    q = q_full[:, :, query_positions, :]
    sel = RandomSelector(seed=42)
    result = sel.select(q, k, v, budget=6, query_positions=query_positions)
    for qi, pos in enumerate(query_positions.tolist()):
        selected = result.indices[0, 0, qi]
        valid = selected[selected >= 0].tolist()
        assert len(valid) == len(set(valid))  # no duplicates
        assert all(v_ <= pos for v_ in valid)


def test_quest_page_bounds_match_brute_force():
    quest = Quest(page_size=4)
    k = torch.randn(1, 1, 10, 3)  # 10 tokens, 3 pages (4,4,2 padded)
    kmin, kmax = quest._page_bounds(k)
    assert kmin.shape == (1, 1, 3, 3)

    # brute force: page 0 = tokens 0-3, page 1 = tokens 4-7, page 2 = token 8-9
    for page_idx, (start, end) in enumerate([(0, 4), (4, 8), (8, 10)]):
        expected_min = k[0, 0, start:end].min(dim=0).values
        expected_max = k[0, 0, start:end].max(dim=0).values
        assert torch.allclose(kmin[0, 0, page_idx], expected_min)
        assert torch.allclose(kmax[0, 0, page_idx], expected_max)


def test_quest_selection_contains_true_top1_for_single_page_dominant_case():
    """Construct keys so one token has a clearly dominant score; Quest
    (which upper-bounds per page) must still find it."""
    head_dim = 4
    kv_len = 32
    k = torch.randn(1, 1, kv_len, head_dim) * 0.1
    q = torch.zeros(1, 1, 1, head_dim)
    q[0, 0, 0] = torch.tensor([10.0, 0.0, 0.0, 0.0])
    dominant_pos = 17
    k[0, 0, dominant_pos] = torch.tensor([5.0, 0.0, 0.0, 0.0])  # huge q.k score
    v = torch.randn(1, 1, kv_len, head_dim)
    query_positions = torch.tensor([kv_len - 1])

    quest = Quest(page_size=4)
    result = quest.select(q, k, v, budget=4, query_positions=query_positions)
    selected = set(result.indices[0, 0, 0].tolist()) - {-1}
    assert dominant_pos in selected
