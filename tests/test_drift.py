"""Tests for the drift-anatomy primitives (§5.1.6), on synthetic
tensors with known ground truth (CPU-only)."""

from __future__ import annotations

import torch

from sparsesel.analysis.phase1.drift import (
    drift_rank,
    mahalanobis_shift,
    normalized_shift,
    principal_angles,
    prompt_baseline,
    score_variance_share,
    topk_overlap_with_mean_substitution,
)


def test_normalized_shift_zero_when_no_drift():
    torch.manual_seed(0)
    prompt_q = torch.randn(100, 8)
    baseline = prompt_baseline(prompt_q)
    d = normalized_shift(baseline.mean, baseline)
    assert abs(d) < 1e-6


def test_normalized_shift_grows_with_offset():
    torch.manual_seed(0)
    prompt_q = torch.randn(200, 8) * 0.1  # tight spread
    baseline = prompt_baseline(prompt_q)
    small_shift = normalized_shift(baseline.mean + 0.1, baseline)
    large_shift = normalized_shift(baseline.mean + 2.0, baseline)
    assert large_shift > small_shift > 0


def test_mahalanobis_shift_zero_at_mean():
    torch.manual_seed(1)
    prompt_q = torch.randn(100, 4)
    baseline = prompt_baseline(prompt_q)
    d = mahalanobis_shift(baseline.mean, baseline)
    assert abs(d) < 1e-4


def test_principal_angles_zero_for_identical_subspaces():
    torch.manual_seed(2)
    x = torch.randn(50, 6)
    angles = principal_angles(x, x, r=3)
    assert torch.allclose(angles, torch.zeros_like(angles), atol=1e-2)


def test_principal_angles_nonzero_for_orthogonal_subspaces():
    # construct two sets of vectors living in orthogonal 2D subspaces of R^4
    n = 50
    torch.manual_seed(3)
    coeffs_a = torch.randn(n, 2)
    coeffs_b = torch.randn(n, 2)
    basis_a = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    basis_b = torch.tensor([[0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    x_a = coeffs_a @ basis_a
    x_b = coeffs_b @ basis_b
    angles = principal_angles(x_a, x_b, r=2)
    assert torch.allclose(angles, torch.full_like(angles, torch.pi / 2), atol=1e-3)


def test_drift_rank_fully_explained_by_one_component_when_1d_trajectory():
    # trajectory moves only along one direction -> participation ratio ~1,
    # variance explained by top-1 ~1.0
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    t = torch.linspace(0, 5, 20).unsqueeze(-1)
    trajectory = t * direction
    result = drift_rank(trajectory, top_ks=(1, 2))
    assert result.variance_explained[1] > 0.99
    assert abs(result.participation_ratio - 1.0) < 0.05


def test_drift_rank_isotropic_noise_spreads_across_components():
    torch.manual_seed(4)
    trajectory = torch.randn(200, 8)  # isotropic noise, no preferred direction
    result = drift_rank(trajectory, top_ks=(1, 8))
    # top-1 component should explain much less than "most" of the variance
    assert result.variance_explained[1] < 0.5
    assert result.participation_ratio > 2.0


def test_score_variance_share_is_one_when_query_equals_mean():
    torch.manual_seed(5)
    keys = torch.randn(30, 8)
    mu_t = torch.randn(8)
    share = score_variance_share(mu_t, mu_t, keys)
    assert abs(share - 1.0) < 1e-5


def test_score_variance_share_is_small_when_mean_is_near_zero():
    torch.manual_seed(6)
    keys = torch.randn(30, 8)
    q_t = torch.randn(8) * 5  # large residual-dominated query
    mu_t = torch.randn(8) * 0.001  # tiny mean component
    share = score_variance_share(q_t, mu_t, keys)
    assert share < 0.05


def test_topk_overlap_full_when_delta_dominates():
    torch.manual_seed(7)
    keys = torch.randn(50, 8)
    delta = torch.randn(8) * 10  # delta dominates the score
    mu_t = torch.randn(8) * 0.01
    mu_p = torch.randn(8) * 0.01
    q_t = mu_t + delta
    overlap = topk_overlap_with_mean_substitution(q_t, mu_t, mu_p, keys, budget=5)
    assert overlap > 0.9


def test_topk_overlap_can_drop_when_mean_dominates_and_differs():
    torch.manual_seed(8)
    keys = torch.randn(200, 8)
    delta = torch.randn(8) * 0.01  # tiny residual
    mu_t = torch.tensor([5.0, 0, 0, 0, 0, 0, 0, 0])
    mu_p = torch.tensor([-5.0, 0, 0, 0, 0, 0, 0, 0])  # very different mean
    q_t = mu_t + delta
    overlap = topk_overlap_with_mean_substitution(q_t, mu_t, mu_p, keys, budget=5)
    assert overlap < 0.9
