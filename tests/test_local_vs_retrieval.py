"""Tests for the local-vs-retrieval analysis (§5.1.3), on synthetic
tensors/dataframes (CPU-only, no model needed)."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.local_vs_retrieval import (
    aggregate_local_vs_retrieval,
    derive_nonlocal_mass_from_online_pass,
    extra_local_stats,
    local_only_fraction,
    prompt_vs_generated_nonlocal_split,
    retrieval_heads,
)


def test_extra_local_stats_zero_nonlocal_when_everything_is_local():
    # kv_len=10, query at position 9, window=2048 >> kv_len -> everything is "local"
    batch, num_heads, num_kv_heads, kv_len, head_dim = 1, 2, 2, 10, 4
    query = torch.randn(batch, num_heads, 1, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    positions = torch.tensor([9])

    df = extra_local_stats(query, key, positions, windows=(2048,), num_sink=128)
    assert (df["nonlocal_mass_w2048"] <= 1e-5).all()


def test_extra_local_stats_captures_nonlocal_mass_with_tiny_window():
    torch.manual_seed(0)
    batch, num_heads, num_kv_heads, kv_len, head_dim = 1, 2, 2, 200, 8
    query = torch.randn(batch, num_heads, 1, head_dim)
    key = torch.randn(batch, num_kv_heads, kv_len, head_dim)
    positions = torch.tensor([199])

    # window=1, num_sink=1 -> almost everything is "non-local"
    df = extra_local_stats(query, key, positions, windows=(1,), num_sink=1)
    assert (df["nonlocal_mass_w1"] > 0.5).any()


def test_local_only_fraction_counts_correctly():
    df = pd.DataFrame({"nonlocal_mass_w512": [0.001, 0.5, 0.02, 0.3]})
    frac = local_only_fraction(df, window=512, threshold=0.99)
    # local-only means nonlocal_mass <= 1-0.99=0.01: only row 0 (0.001) qualifies
    assert frac == 0.25


def test_retrieval_heads_ranks_by_mean_nonlocal_mass():
    df = pd.DataFrame(
        {
            "layer": [0, 0, 1, 1],
            "head": [0, 1, 0, 1],
            "nonlocal_mass_w512": [0.1, 0.9, 0.05, 0.5],
        }
    )
    ranked = retrieval_heads(df, window=512)
    assert ranked.iloc[0]["layer"] == 0 and ranked.iloc[0]["head"] == 1
    assert ranked.iloc[-1]["layer"] == 1 and ranked.iloc[-1]["head"] == 0


def test_prompt_vs_generated_split_returns_empty_dict_without_mass_columns():
    df = pd.DataFrame({"nonlocal_mass_w512": [0.5]})
    result = prompt_vs_generated_nonlocal_split(df, window=512)
    assert result == {}


def test_prompt_vs_generated_split_computes_fraction():
    df = pd.DataFrame(
        {
            "nonlocal_mass_w512": [0.5, 0.5],
            "gen_mass": [0.8, 0.2],
            "prompt_mass": [0.2, 0.8],
        }
    )
    result = prompt_vs_generated_nonlocal_split(df, window=512)
    assert result["n_rows"] == 2
    assert abs(result["gen_frac"] - 0.5) < 1e-6


def test_derive_nonlocal_mass_from_online_pass_matches_definition():
    df = pd.DataFrame(
        {
            "sink_mass": [0.1, 0.05],
            "local_mass_w512": [0.8, 0.5],
        }
    )
    out = derive_nonlocal_mass_from_online_pass(df, windows=(512,))
    assert abs(out["nonlocal_mass_w512"].iloc[0] - 0.1) < 1e-9
    assert abs(out["nonlocal_mass_w512"].iloc[1] - 0.45) < 1e-9


def test_derive_nonlocal_mass_raises_for_missing_window():
    df = pd.DataFrame({"sink_mass": [0.1], "local_mass_w512": [0.8]})
    with pytest.raises(KeyError):
        derive_nonlocal_mass_from_online_pass(df, windows=(2048,))


def test_aggregate_local_vs_retrieval_end_to_end_on_synthetic_online_pass_rows():
    # layer 0 head 0: always local-only (sink+local already covers everything).
    # layer 1 head 0: always needs retrieval (sink+local covers nothing).
    n = 4
    df = pd.DataFrame(
        {
            "layer": [0] * n + [1] * n,
            "head": [0] * n + [0] * n,
            "position": list(range(n)) * 2,
            "prompt_len": [0] * (2 * n),
            "sink_mass": [0.5] * n + [0.0] * n,
            "local_mass_w128": [0.5] * n + [0.0] * n,
            "local_mass_w512": [0.5] * n + [0.0] * n,
            "local_mass_w1024": [0.5] * n + [0.0] * n,
            "gen_mass": [0.0] * n + [0.6] * n,
            "prompt_mass": [0.0] * n + [0.4] * n,
        }
    )
    agg = aggregate_local_vs_retrieval(df, retrieval_head_cutoff=0.5, few_layers_cutoff=1)

    assert agg["n_rows"] == 2 * n
    # layer 0's rows are local-only (nonlocal_mass_w512 == 0 <= 1-0.99); layer 1's are not.
    assert abs(agg["local_only_fraction"]["value"] - 0.5) < 1e-9

    rh = agg["retrieval_heads"]
    assert rh["n_heads"] == 2
    assert rh["n_retrieval_heads"] == 1  # only layer 1 head 0 clears the 0.5 cutoff
    assert rh["ranked"][0]["layer"] == 1 and rh["ranked"][0]["is_retrieval_head"]
    # layer 1 < few_layers_cutoff=1 is False, so the one retrieval head is NOT "in first layers"
    assert rh["n_retrieval_heads_in_first_layers"] == 0

    # all rows land in the [0,512) decode bin; layer 1's non-local mass is 60% generated
    assert len(agg["prompt_vs_generated_nonlocal_by_decode_bin"]) == 1
    assert abs(agg["prompt_vs_generated_nonlocal_by_decode_bin"][0]["gen_frac"] - 0.6) < 1e-9
