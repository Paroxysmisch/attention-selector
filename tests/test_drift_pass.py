"""Tests for the drift pass (§5.1.6 test 1.6), on synthetic tensors
(CPU-only, no model needed) -- exercises `_record_drift` directly,
bypassing the `AttentionInterface` hook machinery (which needs a real
model with a `layer_idx` attribute on its attention module)."""

from __future__ import annotations

import torch

from sparsesel.analysis.phase1.drift_pass import DriftPass, DriftPassConfig, w_start_for


def test_record_drift_produces_rows_for_a_stationary_sequence():
    torch.manual_seed(0)
    num_heads, head_dim = 2, 8
    prompt_len, decode_len = 32, 256
    total_len = prompt_len + decode_len
    query = torch.randn(1, num_heads, total_len, head_dim)
    key = torch.randn(1, num_heads, total_len, head_dim)

    cfg = DriftPassConfig(layers={0}, prompt_len=prompt_len, window_size=32, sample_stride=48)
    dp = DriftPass(cfg)
    dp._record_drift(0, query, key)

    shift_df, rank_df, sample_df = dp.to_dataframes()
    assert len(shift_df) == num_heads * (decode_len // cfg.window_size)
    assert set(shift_df["layer"].unique()) == {0}
    assert (shift_df["normalized_shift"] >= 0).all()

    assert len(rank_df) == num_heads
    assert (rank_df["participation_ratio"] >= 1.0).all()
    assert (rank_df["variance_explained_top8"] <= 1.0 + 1e-6).all()

    assert len(sample_df) > 0
    assert sample_df["score_variance_share"].between(0, 1).all()
    assert sample_df["topk_overlap_mean_sub"].between(0, 1).all()


def test_record_drift_samples_when_stride_is_a_multiple_of_window_size():
    """Regression test: the production defaults (window_size=64,
    sample_stride=256) have sample_stride as an exact multiple of
    window_size, which used to make every sample position land exactly on
    a window boundary and get skipped -- silently zeroing out sample_df on
    every real run. See src/sparsesel/analysis/phase1/drift_pass.py."""
    torch.manual_seed(0)
    num_heads, head_dim = 2, 8
    prompt_len, decode_len = 32, 512
    total_len = prompt_len + decode_len
    query = torch.randn(1, num_heads, total_len, head_dim)
    key = torch.randn(1, num_heads, total_len, head_dim)

    cfg = DriftPassConfig(layers={0}, prompt_len=prompt_len, window_size=64, sample_stride=256)
    dp = DriftPass(cfg)
    dp._record_drift(0, query, key)

    _, _, sample_df = dp.to_dataframes()
    assert len(sample_df) > 0


def test_record_drift_detects_real_drift_via_normalized_shift():
    """A query stream whose mean shifts far from the prompt mean partway
    through decoding should show a much larger normalized_shift in the
    shifted windows than in windows still near the prompt mean."""
    torch.manual_seed(1)
    num_heads, head_dim = 1, 4
    prompt_len, window_size = 32, 32
    prompt_q = torch.randn(1, num_heads, prompt_len, head_dim) * 0.1
    near_q = torch.randn(1, num_heads, window_size, head_dim) * 0.1
    far_q = torch.randn(1, num_heads, window_size, head_dim) * 0.1 + 20.0
    query = torch.cat([prompt_q, near_q, far_q], dim=2)
    key = torch.randn_like(query)

    cfg = DriftPassConfig(layers={0}, prompt_len=prompt_len, window_size=window_size)
    dp = DriftPass(cfg)
    dp._record_drift(0, query, key)

    shift_df, _, _ = dp.to_dataframes()
    near_shift = shift_df.iloc[0]["normalized_shift"]
    far_shift = shift_df.iloc[1]["normalized_shift"]
    assert far_shift > 10 * near_shift


def test_record_drift_skips_layers_not_in_config():
    query = torch.randn(1, 1, 100, 4)
    key = torch.randn(1, 1, 100, 4)
    cfg = DriftPassConfig(layers={5}, prompt_len=32, window_size=16)
    dp = DriftPass(cfg)
    dp._record_drift(0, query, key)  # layer 0 not in {5} -- but _record_drift itself doesn't filter
    # (filtering happens in _attention_fn); calling it directly always records.
    shift_df, _, _ = dp.to_dataframes()
    assert len(shift_df) > 0


def test_record_drift_skips_short_sequences():
    query = torch.randn(1, 1, 40, 4)
    key = torch.randn(1, 1, 40, 4)
    cfg = DriftPassConfig(layers={0}, prompt_len=32, window_size=64)
    dp = DriftPass(cfg)
    dp._record_drift(0, query, key)  # decode_len=8 < window_size=64 -> no-op
    shift_df, rank_df, sample_df = dp.to_dataframes()
    assert len(shift_df) == 0 and len(rank_df) == 0 and len(sample_df) == 0


def test_w_start_for_clamps_to_last_window():
    starts = [32, 64, 96]
    assert w_start_for(32, starts, 32) == 32
    assert w_start_for(50, starts, 32) == 32
    assert w_start_for(96, starts, 32) == 96
    assert w_start_for(200, starts, 32) == 96  # clamped, not out of range


def test_w_start_for_empty_windows_returns_position():
    assert w_start_for(42, [], 32) == 42
