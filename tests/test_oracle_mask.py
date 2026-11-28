"""Correctness tests for the Phase 1 oracle masking engine (§4.1)."""

from __future__ import annotations

import pytest
import torch

from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine


class _FakeModule:
    def __init__(self, layer_idx: int = 0):
        self.layer_idx = layer_idx


def _brute_force_topk_allowed(
    dense_probs: torch.Tensor,
    abs_positions: torch.Tensor,
    num_sink: int,
    num_local: int,
    budget: int,
    num_kv_groups: int,
) -> torch.Tensor:
    """Independent, loop-based reference for the sink+local+topk allowed
    mask, used to check the vectorized implementation."""
    batch, num_q_heads, n_rows, kv_len = dense_probs.shape
    allowed = torch.zeros_like(dense_probs, dtype=torch.bool)
    for b in range(batch):
        for qi in range(n_rows):
            pos = int(abs_positions[qi].item())
            sink = set(range(min(num_sink, pos + 1)))
            local = set(range(max(0, pos - num_local + 1), pos + 1))
            fixed = sink | local
            if num_kv_groups > 1:
                for g in range(num_q_heads // num_kv_groups):
                    heads = range(g * num_kv_groups, (g + 1) * num_kv_groups)
                    group_mass = torch.zeros(kv_len)
                    for h in heads:
                        group_mass += dense_probs[b, h, qi, :]
                    candidates = [
                        (s, group_mass[s].item()) for s in range(pos + 1) if s not in fixed
                    ]
                    candidates.sort(key=lambda x: -x[1])
                    extra = max(0, budget - len(fixed))
                    chosen = fixed | {s for s, _ in candidates[:extra]}
                    for h in heads:
                        for s in chosen:
                            allowed[b, h, qi, s] = True
            else:
                for h in range(num_q_heads):
                    candidates = [
                        (s, dense_probs[b, h, qi, s].item())
                        for s in range(pos + 1)
                        if s not in fixed
                    ]
                    candidates.sort(key=lambda x: -x[1])
                    extra = max(0, budget - len(fixed))
                    chosen = fixed | {s for s, _ in candidates[:extra]}
                    for s in chosen:
                        allowed[b, h, qi, s] = True
    return allowed


def _dense_probs_from(
    q: torch.Tensor, k_exp: torch.Tensor, abs_positions: torch.Tensor
) -> torch.Tensor:
    scale = 1.0 / (q.shape[-1] ** 0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k_exp) * scale
    kv_len = k_exp.shape[2]
    key_idx = torch.arange(kv_len).view(1, 1, 1, kv_len)
    mask = key_idx > abs_positions.view(1, 1, -1, 1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


@pytest.mark.parametrize("granularity", ["per_query_head", "per_kv_head"])
def test_topk_matches_brute_force(granularity):
    torch.manual_seed(0)
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 4, 2, 20, 8
    num_kv_groups = num_q_heads // num_kv_heads
    n_rows = 5
    abs_positions = torch.tensor([10, 12, 14, 16, 19])

    q = torch.randn(batch, num_q_heads, n_rows, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    k_exp = k.repeat_interleave(num_kv_groups, dim=1)
    dense_probs = _dense_probs_from(q, k_exp, abs_positions)

    cfg = OracleMaskConfig(rule="topk", budget=6, granularity=granularity, num_sink=2, num_local=2)
    engine = OracleMaskEngine(cfg)
    allowed = engine._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups
    )

    groups_for_brute = num_kv_groups if granularity == "per_kv_head" else 1
    expected = _brute_force_topk_allowed(
        dense_probs, abs_positions, cfg.num_sink, cfg.num_local, cfg.budget, groups_for_brute
    )
    assert torch.equal(allowed, expected)


def test_topk_budget_infinite_selects_everything_causally_visible():
    torch.manual_seed(1)
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 2, 2, 15, 4
    n_rows = 3
    abs_positions = torch.tensor([5, 9, 14])
    q = torch.randn(batch, num_q_heads, n_rows, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    dense_probs = _dense_probs_from(q, k, abs_positions)

    cfg = OracleMaskConfig(
        rule="topk", budget=10_000, granularity="per_query_head", num_sink=0, num_local=0
    )
    engine = OracleMaskEngine(cfg)
    allowed = engine._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups=1
    )

    key_idx = torch.arange(kv_len).view(1, -1)
    causal_visible = key_idx <= abs_positions.view(-1, 1)
    expected = causal_visible.view(1, 1, n_rows, kv_len).expand(batch, num_q_heads, n_rows, kv_len)
    assert torch.equal(allowed, expected)


def test_topp_reaches_target_mass():
    torch.manual_seed(2)
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 1, 2, 2, 30, 8
    n_rows = 4
    abs_positions = torch.tensor([10, 15, 20, 29])
    q = torch.randn(batch, num_q_heads, n_rows, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    dense_probs = _dense_probs_from(q, k, abs_positions)

    cfg = OracleMaskConfig(
        rule="topp", top_p=0.9, budget=10_000, granularity="per_query_head", num_sink=1, num_local=1
    )
    engine = OracleMaskEngine(cfg)
    allowed = engine._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups=1
    )

    captured = dense_probs.masked_fill(~allowed, 0.0).sum(dim=-1)
    # every row/head should have captured at least p=0.9 of the (causal) dense mass
    assert (captured >= 0.9 - 1e-4).all()


def test_rule_none_is_sink_plus_local_only():
    abs_positions = torch.tensor([50])
    kv_len = 100
    batch, num_q_heads = 1, 1
    dense_probs = torch.full((batch, num_q_heads, 1, kv_len), 1.0 / 51)
    key_idx = torch.arange(kv_len).view(1, -1)
    dense_probs = dense_probs.masked_fill((key_idx > 50).view(1, 1, 1, -1), 0.0)

    cfg = OracleMaskConfig(rule="none", num_sink=5, num_local=5)
    engine = OracleMaskEngine(cfg)
    allowed = engine._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups=1
    )

    expected_positions = set(range(5)) | set(range(46, 51))
    got_positions = set(torch.where(allowed[0, 0, 0])[0].tolist())
    assert got_positions == expected_positions


def test_single_step_mode_leaves_non_sparse_rows_dense():
    torch.manual_seed(3)
    cfg = OracleMaskConfig(
        rule="topk", budget=3, num_sink=0, num_local=0, sparse_query_positions=frozenset({1})
    )
    engine = OracleMaskEngine(cfg)
    module = _FakeModule(layer_idx=0)

    batch, num_q_heads, num_kv_heads, head_dim = 1, 2, 2, 4
    seq_len, kv_len = 3, 3  # full prefill-style forward, prompt_len offset 0
    query = torch.randn(batch, num_q_heads, seq_len, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    value = torch.randn(batch, num_kv_heads, kv_len, head_dim)

    out, _ = engine._attention_fn(module, query, key, value, attention_mask=None)  # type: ignore[arg-type]
    # engine output contract matches sdpa_attention_forward: (batch, seq, heads, dim)
    assert out.shape == (batch, seq_len, num_q_heads, head_dim)

    # dense reference via plain causal softmax, (batch, heads, seq, dim)
    scale = 1.0 / (head_dim**0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), key.float()) * scale
    causal = torch.triu(torch.ones(seq_len, kv_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal.view(1, 1, seq_len, kv_len), float("-inf"))
    dense_probs = torch.softmax(scores, dim=-1)
    dense_out = torch.einsum("bhqk,bhkd->bhqd", dense_probs, value.float()).transpose(1, 2)

    # row 0 and row 2 are not in sparse_query_positions -> must equal dense exactly
    assert torch.allclose(out[:, 0, :, :].float(), dense_out[:, 0, :, :], atol=1e-5)
    assert torch.allclose(out[:, 2, :, :].float(), dense_out[:, 2, :, :], atol=1e-5)


def test_budget_infinite_end_to_end_matches_dense_attention_fn():
    torch.manual_seed(4)
    cfg = OracleMaskConfig(rule="topk", budget=10_000, num_sink=0, num_local=0)
    engine = OracleMaskEngine(cfg)
    module = _FakeModule(layer_idx=0)

    batch, num_q_heads, num_kv_heads, head_dim = 1, 4, 2, 8
    seq_len, kv_len = 6, 6
    query = torch.randn(batch, num_q_heads, seq_len, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    value = torch.randn(batch, num_kv_heads, kv_len, head_dim)

    out, _ = engine._attention_fn(module, query, key, value, attention_mask=None)  # type: ignore[arg-type]
    assert out.shape == (batch, seq_len, num_q_heads, head_dim)

    num_kv_groups = num_q_heads // num_kv_heads
    k_exp = key.repeat_interleave(num_kv_groups, dim=1).float()
    v_exp = value.repeat_interleave(num_kv_groups, dim=1).float()
    scale = 1.0 / (head_dim**0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), k_exp) * scale
    causal = torch.triu(torch.ones(seq_len, kv_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal.view(1, 1, seq_len, kv_len), float("-inf"))
    dense_probs = torch.softmax(scores, dim=-1)
    dense_out = torch.einsum("bhqk,bhkd->bhqd", dense_probs, v_exp).transpose(1, 2)

    assert torch.allclose(out.float(), dense_out, atol=1e-5)


def test_dense_layer_bypasses_sparsification():
    cfg = OracleMaskConfig(rule="topk", budget=1, sparse_layers={1})
    engine = OracleMaskEngine(cfg)
    module = _FakeModule(layer_idx=0)  # layer 0 is NOT in sparse_layers -> must be dense

    batch, num_q_heads, num_kv_heads, head_dim = 1, 2, 2, 4
    seq_len, kv_len = 4, 4
    query = torch.randn(batch, num_q_heads, seq_len, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    value = torch.randn(batch, num_kv_heads, kv_len, head_dim)

    out, _ = engine._attention_fn(module, query, key, value, attention_mask=None)  # type: ignore[arg-type]
    assert out.shape == (batch, seq_len, num_q_heads, head_dim)

    scale = 1.0 / (head_dim**0.5)
    scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), key.float()) * scale
    causal = torch.triu(torch.ones(seq_len, kv_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal.view(1, 1, seq_len, kv_len), float("-inf"))
    dense_probs = torch.softmax(scores, dim=-1)
    dense_out = torch.einsum("bhqk,bhkd->bhqd", dense_probs, value.float()).transpose(1, 2)
    assert torch.allclose(out.float(), dense_out, atol=1e-4)


# --- left-padded batch support (test 1.2b, §5.1.2b) ---------------------
#
# AIME prompts vary a lot in length (55-401 tokens, measured directly on
# Qwen3-8B while building 1.2b); batching them for free-running
# generation requires left-padding, which -- unless the engine is told
# about it -- would (a) let a sequence attend to its own leading pad
# tokens (nothing today excludes them) and (b) compute "sink = first
# num_sink tokens" relative to the padded frame's position 0, which for
# a short, heavily-padded sequence can be entirely padding rather than
# real content. `key_valid`/`sink_offsets` fix both; these tests check
# the padded behavior is correct and that leaving both at their default
# (None) is bit-for-bit identical to every test above.


def test_padding_aware_matches_unpadded_when_no_padding_present():
    """key_valid=all-True, sink_offsets=0 must reproduce the exact same
    allowed mask as the no-padding-info path (regression safety)."""
    torch.manual_seed(3)
    batch, num_q_heads, num_kv_heads, kv_len, head_dim = 2, 4, 2, 20, 8
    num_kv_groups = num_q_heads // num_kv_heads
    n_rows = 5
    abs_positions = torch.tensor([10, 12, 14, 16, 19])

    q = torch.randn(batch, num_q_heads, n_rows, head_dim)
    k = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    k_exp = k.repeat_interleave(num_kv_groups, dim=1)
    dense_probs = _dense_probs_from(q, k_exp, abs_positions)

    cfg_plain = OracleMaskConfig(rule="topk", budget=6, num_sink=2, num_local=2)
    plain = OracleMaskEngine(cfg_plain)._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups
    )

    cfg_padded = OracleMaskConfig(
        rule="topk",
        budget=6,
        num_sink=2,
        num_local=2,
        key_valid=torch.ones(batch, kv_len, dtype=torch.bool),
        sink_offsets=torch.zeros(batch, dtype=torch.long),
    )
    padded = OracleMaskEngine(cfg_padded)._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups
    )
    assert torch.equal(plain, padded)


def test_padding_aware_never_selects_a_pad_token():
    """One heavily-padded sequence (only the last 6 of 20 keys are real)
    whose pad positions carry *huge* synthetic mass -- if padding
    exclusion were broken, the pads would dominate the top-k selection.
    They must never appear in `allowed` regardless."""
    batch, num_q_heads, kv_len = 1, 2, 20
    n_rows = 1
    real_start = 14  # 14 leading pad positions, 6 real tokens [14, 20)
    abs_positions = torch.tensor([kv_len - 1])  # last position is the query row

    dense_probs = torch.zeros(batch, num_q_heads, n_rows, kv_len)
    dense_probs[:, :, :, :real_start] = 10.0  # huge mass on the pad region
    dense_probs[:, :, :, real_start:] = 1.0
    dense_probs = dense_probs / dense_probs.sum(dim=-1, keepdim=True)

    key_valid = torch.zeros(batch, kv_len, dtype=torch.bool)
    key_valid[:, real_start:] = True
    sink_offsets = torch.tensor([real_start])

    cfg = OracleMaskConfig(
        rule="topk",
        budget=3,
        num_sink=2,
        num_local=2,
        key_valid=key_valid,
        sink_offsets=sink_offsets,
    )
    allowed = OracleMaskEngine(cfg)._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups=1
    )
    assert not bool(allowed[:, :, :, :real_start].any().item())


def test_padding_aware_sink_covers_first_real_tokens_not_frame_position_zero():
    """sink_offsets shifts "first num_sink tokens" to be relative to each
    sequence's own real content, not the padded frame's position 0."""
    batch, num_q_heads, kv_len = 1, 1, 10
    n_rows = 1
    real_start = 4
    abs_positions = torch.tensor([kv_len - 1])

    dense_probs = torch.full((batch, num_q_heads, n_rows, kv_len), 1.0 / kv_len)
    key_valid = torch.zeros(batch, kv_len, dtype=torch.bool)
    key_valid[:, real_start:] = True
    sink_offsets = torch.tensor([real_start])

    cfg = OracleMaskConfig(
        rule="none",  # sink+local only, easiest to inspect directly
        num_sink=2,
        num_local=0,
        key_valid=key_valid,
        sink_offsets=sink_offsets,
    )
    allowed = OracleMaskEngine(cfg)._build_allowed_mask(
        dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups=1
    )
    selected = allowed[0, 0, 0, :].nonzero(as_tuple=True)[0].tolist()
    # sink should be [real_start, real_start+2) = [4, 6), never the padded
    # frame's [0, 2) (which is entirely pad and must be excluded).
    assert 4 in selected and 5 in selected
    assert 0 not in selected and 1 not in selected


def test_padding_aware_attention_fn_output_ignores_pad_key_value_content():
    """End-to-end through `_attention_fn`: corrupting the K/V tensors at
    pad positions with extreme values must not change the output at all
    -- if it did, the engine would be attending to padding."""
    cfg_kwargs = dict(rule="topk", budget=4, num_sink=1, num_local=1)
    batch, num_q_heads, num_kv_heads, head_dim = 1, 2, 2, 4
    seq_len, kv_len = 1, 10
    real_start = 6

    torch.manual_seed(4)
    query = torch.randn(batch, num_q_heads, seq_len, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    value = torch.randn(batch, num_kv_heads, kv_len, head_dim)

    key_valid = torch.zeros(batch, kv_len, dtype=torch.bool)
    key_valid[:, real_start:] = True
    sink_offsets = torch.tensor([real_start])

    cfg = OracleMaskConfig(**cfg_kwargs, key_valid=key_valid, sink_offsets=sink_offsets)  # type: ignore[arg-type]
    module = _FakeModule(layer_idx=0)
    out_a, _ = OracleMaskEngine(cfg)._attention_fn(module, query, key, value, attention_mask=None)  # type: ignore[arg-type]

    key_corrupted = key.clone()
    value_corrupted = value.clone()
    key_corrupted[:, :, :real_start, :] = 1e4
    value_corrupted[:, :, :real_start, :] = 1e4

    engine_b = OracleMaskEngine(cfg)
    out_b, _ = engine_b._attention_fn(
        module,  # type: ignore[arg-type]
        query,
        key_corrupted,
        value_corrupted,
        attention_mask=None,
    )
    assert torch.allclose(out_a.float(), out_b.float(), atol=1e-5)


def test_padding_aware_pad_query_rows_never_produce_nan():
    """A pad *query* row has every key masked (itself included, since
    it's invalid too) -- softmax(-inf everywhere) is 0/0 = NaN. Caught
    via a real multi-layer forward (test_oracle_decode.py), where the
    NaN silently corrupted *every* row's output at later layers via
    `0 * NaN = NaN` once the pad row's NaN output became a later
    layer's K/V. Reproduced directly here at the single-layer level:
    none of `_attention_fn`'s output may ever be NaN when some query
    rows are themselves padding."""
    batch, num_q_heads, num_kv_heads, head_dim = 1, 2, 2, 4
    seq_len, kv_len = 10, 10
    real_start = 6  # rows/keys [0, real_start) are padding

    torch.manual_seed(5)
    query = torch.randn(batch, num_q_heads, seq_len, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    value = torch.randn(batch, num_kv_heads, kv_len, head_dim)

    key_valid = torch.zeros(batch, kv_len, dtype=torch.bool)
    key_valid[:, real_start:] = True
    sink_offsets = torch.tensor([real_start])

    cfg = OracleMaskConfig(
        rule="topk",
        budget=4,
        num_sink=1,
        num_local=1,
        key_valid=key_valid,
        sink_offsets=sink_offsets,
    )
    module = _FakeModule(layer_idx=0)
    out, _ = OracleMaskEngine(cfg)._attention_fn(module, query, key, value, attention_mask=None)  # type: ignore[arg-type]
    assert not torch.isnan(out).any()
