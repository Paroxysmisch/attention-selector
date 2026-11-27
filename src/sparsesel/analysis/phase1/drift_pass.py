"""Test 1.6 (§5.1.6) -- drift anatomy, run on real decode trajectories.

Unlike the online pass (§4.3), this needs more than per-position scalar
reductions: `drift.py`'s primitives (prompt_baseline, principal_angles,
drift_rank, ...) operate on *sets* of raw query vectors. The trick that
keeps this cheap is that a teacher-forced forward already has every
layer's full-sequence query tensor in memory for the duration of one
attention call (the same tensor `online_pass.py` reduces to scalars and
discards) -- so for a *few* selected layers, this module runs `drift.py`
directly on slices of that tensor inside the hook and only ever persists
the resulting small per-(layer, head, window) scalars, never the raw
query tensors themselves. No extra forward pass, no extra disk cost
beyond a few floats per window.

Decode-position windows are fixed, non-overlapping chunks of
`window_size` tokens (not the four coarse §3 position bins used
elsewhere): with only ~4 coarse bins, `drift_rank`'s top-4 components
would trivially explain 100% of a rank-<=4 trajectory, which would make
P1.6's "top-4 explain >=70%" claim untestable. Finer windows give dozens
of trajectory points per trace, so the PCA rank question is real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from transformers import AttentionInterface, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.analysis.phase1.drift import (
    DriftRankResult,
    PromptBaseline,
    drift_rank,
    mahalanobis_shift,
    normalized_shift,
    principal_angles,
    prompt_baseline,
    score_variance_share,
    topk_overlap_with_mean_substitution,
)

ATTENTION_FN_NAME = "sparsesel_drift_pass"

DEFAULT_WINDOW_SIZE = 64
DEFAULT_PCA_RANK = 8
DEFAULT_SAMPLE_STRIDE = 256  # positions between score_variance_share/topk_overlap samples
DEFAULT_BUDGET_FRACTION = 0.02  # matches the project-wide 2% oracle-top-k convention


def w_start_for(pos: int, window_starts: list[int], window_size: int) -> int:
    """The start of the window containing `pos` (assumes non-overlapping,
    `window_size`-spaced windows beginning at `window_starts[0]`)."""
    if not window_starts:
        return pos
    first = window_starts[0]
    idx = max(0, (pos - first) // window_size)
    idx = min(idx, len(window_starts) - 1)
    return window_starts[idx]


@dataclass
class DriftPassConfig:
    layers: set[int]
    prompt_len: int = 0
    window_size: int = DEFAULT_WINDOW_SIZE
    pca_rank: int = DEFAULT_PCA_RANK
    sample_stride: int = DEFAULT_SAMPLE_STRIDE
    budget_fraction: float = DEFAULT_BUDGET_FRACTION
    min_prompt_tokens: int = 8  # need >=2 for a covariance; a few more for it to be meaningful


@dataclass
class DriftPass:
    """Owns the registered attention fn and the accumulated result rows.

    Usage mirrors `OnlinePass`:
        dp = DriftPass(DriftPassConfig(layers={0, 18, 35}, prompt_len=P))
        dp.install(model)
        with torch.no_grad():
            model(input_ids=full_ids)
        dp.uninstall(model)
        shift_df, rank_df, sample_df = dp.to_dataframes()
    """

    config: DriftPassConfig
    shift_rows: list[dict[str, Any]] = field(default_factory=list)
    rank_rows: list[dict[str, Any]] = field(default_factory=list)
    sample_rows: list[dict[str, Any]] = field(default_factory=list)
    _registered_name: str | None = None

    def _attention_fn(
        self,
        module: torch.nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        out, _ = sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
        layer_idx: int = getattr(module, "layer_idx", -1)
        if layer_idx in self.config.layers:
            n_kv_groups = getattr(module, "num_key_value_groups", 1)
            key_expanded = key.repeat_interleave(n_kv_groups, dim=1) if n_kv_groups > 1 else key
            self._record_drift(layer_idx, query, key_expanded)
        return out, None

    def _record_drift(self, layer_idx: int, query: Tensor, key: Tensor) -> None:
        cfg = self.config
        total_len = query.shape[2]
        prompt_len = cfg.prompt_len
        decode_len = total_len - prompt_len
        if prompt_len < cfg.min_prompt_tokens or decode_len < cfg.window_size:
            return

        num_heads = query.shape[1]
        window_starts = list(range(prompt_len, total_len - cfg.window_size + 1, cfg.window_size))

        for h in range(num_heads):
            prompt_q = query[0, h, :prompt_len, :].float()
            baseline: PromptBaseline = prompt_baseline(prompt_q)

            window_means: list[Tensor] = []
            for w_start in window_starts:
                w_end = w_start + cfg.window_size
                window_q = query[0, h, w_start:w_end, :].float()
                window_mean = window_q.mean(dim=0)
                window_means.append(window_mean)
                self.shift_rows.append(
                    {
                        "layer": layer_idx,
                        "head": h,
                        "window_start_decode": w_start - prompt_len,
                        "normalized_shift": normalized_shift(window_mean, baseline),
                        "mahalanobis_shift": mahalanobis_shift(window_mean, baseline),
                    }
                )

            if len(window_means) >= 2:
                mu_p = baseline.mean
                mu_traj = torch.stack(window_means) - mu_p
                rank_result: DriftRankResult = drift_rank(mu_traj)
                angles = principal_angles(
                    prompt_q, query[0, h, prompt_len:total_len, :].float(), r=cfg.pca_rank
                )
                self.rank_rows.append(
                    {
                        "layer": layer_idx,
                        "head": h,
                        "n_windows": len(window_means),
                        "participation_ratio": rank_result.participation_ratio,
                        **{
                            f"variance_explained_top{k}": v
                            for k, v in rank_result.variance_explained.items()
                        },
                        "mean_principal_angle_rad": float(angles.mean()),
                        "min_principal_angle_rad": float(angles.min()),
                    }
                )

            sample_positions = range(prompt_len, total_len, cfg.sample_stride)
            for pos in sample_positions:
                # Use the window containing `pos - 1`, not `pos` itself: when
                # `sample_stride` is a multiple of `window_size` (as the
                # defaults are), `pos` always lands exactly on a window
                # boundary, so `w_start_for(pos, ...)` always returns `pos`
                # itself and every sample gets skipped below.
                w_start = w_start_for(pos - 1, window_starts, cfg.window_size)
                if pos - w_start < 1:
                    continue
                mu_t = query[0, h, w_start:pos, :].float().mean(dim=0)
                q_t = query[0, h, pos, :].float()
                keys_so_far = key[0, h, : pos + 1, :].float()
                budget = max(1, round(cfg.budget_fraction * keys_so_far.shape[0]))
                self.sample_rows.append(
                    {
                        "layer": layer_idx,
                        "head": h,
                        "position_decode": pos - prompt_len,
                        "score_variance_share": score_variance_share(q_t, mu_t, keys_so_far),
                        "topk_overlap_mean_sub": topk_overlap_with_mean_substitution(
                            q_t, mu_t, baseline.mean, keys_so_far, budget
                        ),
                    }
                )

    def install(self, model: PreTrainedModel) -> None:
        name = f"{ATTENTION_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model: PreTrainedModel) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    def to_dataframes(self):
        import pandas as pd

        return (
            pd.DataFrame(self.shift_rows),
            pd.DataFrame(self.rank_rows),
            pd.DataFrame(self.sample_rows),
        )
