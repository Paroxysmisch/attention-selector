"""Test 1.6 -- drift anatomy: is drift real, low-rank, and on the query
or key side?

Implements: the normalized/Mahalanobis shift d_t, principal-angle
subspace comparison, PCA-based drift-rank statistics (participation
ratio, variance explained), the score-variance decomposition into a
mean-term share, and a top-k-set-change check when the decode-window
mean is substituted back to the prompt mean.

Not implemented this pass (documented gap, not silently skipped): the
training-free 32-bit sign-code proxy and its entropy/mutual-information
tracking against decode position (§5.1.6 last paragraph) -- flagged in
docs/PLAN_phase1.md and the Phase 1 report as a Phase 1 gap, follow-up
work rather than a finding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class PromptBaseline:
    mean: Tensor  # (head_dim,)
    cov: Tensor  # (head_dim, head_dim)


def prompt_baseline(prompt_queries: Tensor) -> PromptBaseline:
    """prompt_queries: (n_prompt, head_dim)."""
    mean = prompt_queries.mean(dim=0)
    centered = prompt_queries - mean
    n = prompt_queries.shape[0]
    cov = (centered.T @ centered) / max(n - 1, 1)
    return PromptBaseline(mean=mean, cov=cov)


def normalized_shift(window_mean: Tensor, baseline: PromptBaseline) -> float:
    """d_t = ||mu_t - mu_P||_2 / sqrt(tr(Sigma_P)/d) (§5.1.6)."""
    d = baseline.mean.shape[-1]
    denom = torch.sqrt(torch.diagonal(baseline.cov).sum() / d).clamp_min(1e-12)
    return float((window_mean - baseline.mean).norm() / denom)


def mahalanobis_shift(window_mean: Tensor, baseline: PromptBaseline, ridge: float = 1e-3) -> float:
    """Mahalanobis version with ridge shrinkage: sqrt(delta^T (Sigma_P +
    ridge*I)^-1 delta)."""
    d = baseline.mean.shape[-1]
    reg_cov = baseline.cov + ridge * torch.eye(d, device=baseline.cov.device)
    delta = (window_mean - baseline.mean).unsqueeze(-1)
    inv = torch.linalg.solve(reg_cov, delta)
    return float(torch.sqrt((delta.T @ inv).clamp_min(0)).item())


def principal_angles(x_a: Tensor, x_b: Tensor, r: int) -> Tensor:
    """Principal angles (radians) between the top-r principal subspaces
    of two sets of vectors. x_a, x_b: (n, head_dim), each centered
    internally. Returns (min(r, rank),) angles, ascending."""
    a_centered = x_a - x_a.mean(dim=0)
    b_centered = x_b - x_b.mean(dim=0)
    # The subspace basis lives in feature (head_dim) space, i.e. the
    # *right* singular vectors V (rows of Vh), not the left singular
    # vectors U (which live in observation/sample space).
    _, _, vh_a = torch.linalg.svd(a_centered, full_matrices=False)
    _, _, vh_b = torch.linalg.svd(b_centered, full_matrices=False)
    r_eff = min(r, vh_a.shape[0], vh_b.shape[0])
    qa = vh_a[:r_eff, :].T
    qb = vh_b[:r_eff, :].T
    m = qa.T @ qb
    singular_values = torch.linalg.svdvals(m).clamp(max=1.0, min=-1.0)
    return torch.arccos(singular_values)


@dataclass
class DriftRankResult:
    participation_ratio: float
    variance_explained: dict[int, float]  # {1: ..., 2: ..., 4: ..., 8: ...}


def drift_rank(mu_trajectory: Tensor, top_ks: tuple[int, ...] = (1, 2, 4, 8)) -> DriftRankResult:
    """PCA of the trajectory mu_t - mu_P (already-centered input expected:
    pass `mu_trajectory - mu_P` as `mu_trajectory`). Returns the
    participation ratio ((sum λ)^2 / sum λ^2) and variance explained by
    the top-k components for k in `top_ks`."""
    centered = mu_trajectory - mu_trajectory.mean(dim=0)
    _, s, _ = torch.linalg.svd(centered, full_matrices=False)
    eigvals = s**2
    total = eigvals.sum().clamp_min(1e-12)
    participation_ratio = float((eigvals.sum() ** 2) / (eigvals**2).sum().clamp_min(1e-12))
    variance_explained = {}
    for k in top_ks:
        k_eff = min(k, eigvals.shape[0])
        variance_explained[k] = float(eigvals[:k_eff].sum() / total)
    return DriftRankResult(
        participation_ratio=participation_ratio, variance_explained=variance_explained
    )


def score_variance_share(q_t: Tensor, mu_t: Tensor, keys: Tensor) -> float:
    """Fraction of across-key score variance (for one query position)
    explained by the moving-mean term mu_t^T k_s vs the full q_t^T k_s.
    q_t, mu_t: (head_dim,). keys: (kv_len, head_dim)."""
    full_scores = keys @ q_t
    mean_scores = keys @ mu_t
    var_full = full_scores.var()
    if var_full <= 1e-12:
        return float("nan")
    var_mean = mean_scores.var()
    return float((var_mean / var_full).clamp(max=1.0))


def topk_overlap_with_mean_substitution(
    q_t: Tensor, mu_t: Tensor, mu_p: Tensor, keys: Tensor, budget: int
) -> float:
    """Overlap (0-1) between top-k(q_t . k) and top-k((mu_P + (q_t-mu_t)) . k)
    -- how much the selected set changes if the decode-time mean is
    replaced by the (stale) prompt-fitted mean, keeping the residual
    direction fixed."""
    delta_t = q_t - mu_t
    q_prime = mu_p + delta_t
    scores_orig = keys @ q_t
    scores_sub = keys @ q_prime
    k = min(budget, keys.shape[0])
    top_orig = set(torch.topk(scores_orig, k).indices.tolist())
    top_sub = set(torch.topk(scores_sub, k).indices.tolist())
    return len(top_orig & top_sub) / k
