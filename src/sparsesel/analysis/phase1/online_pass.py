"""Online analysis pass (Phase 1 §4.3).

A teacher-forced forward that computes oracle statistics for chosen
layers at chosen query positions *inside* the attention call itself,
without storing q/k/v tensors beyond the current layer's forward. This
is the default data path for every offline-labelled Phase 1 test at
8B-model scale (see docs/PLAN_phase1.md §0.1): Phase 0 only stored full
tensors for a handful of sampled layers; this lets every test use *all*
layers without the storage cost of keeping raw tensors around.

Reuses `capture/oracle_stats.py`'s vectorized primitives -- the same
functions Phase 0's pilot used after the fact on stored tensors -- just
called per-layer, inline, with the result immediately reduced to a few
floats per (layer, head, position) row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from transformers import AttentionInterface, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward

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

ATTENTION_FN_NAME = "sparsesel_online_pass"

DEFAULT_MASS_THRESHOLDS = (0.9, 0.95, 0.99)
DEFAULT_LOCAL_WINDOWS = (128, 512, 1024)


@dataclass
class OnlinePassConfig:
    mass_thresholds: tuple[float, ...] = DEFAULT_MASS_THRESHOLDS
    local_windows: tuple[int, ...] = DEFAULT_LOCAL_WINDOWS
    num_sink: int = 128
    num_local: int = 128
    prompt_len: int = 0
    query_positions: Tensor | None = None  # absolute positions to record; None = every position
    layers: set[int] | None = None  # None = every layer


@dataclass
class OnlinePass:
    """Owns the registered attention fn and the accumulated stat rows.

    Usage:
        op = OnlinePass(OnlinePassConfig(prompt_len=P, query_positions=pos))
        op.install(model)
        with torch.no_grad():
            model(input_ids=full_ids)
        df = op.to_dataframe()
        op.uninstall(model)
    """

    config: OnlinePassConfig
    rows: list[dict[str, Any]] = field(default_factory=list)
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
        cfg = self.config
        if cfg.layers is None or layer_idx in cfg.layers:
            self._record_stats(layer_idx, query, key)
        return out, None

    def _record_stats(self, layer_idx: int, query: Tensor, key: Tensor) -> None:
        cfg = self.config
        seq_len = query.shape[2]
        kv_len = key.shape[2]
        offset = kv_len - seq_len
        abs_positions_all = torch.arange(offset, offset + seq_len, device=query.device)

        if cfg.query_positions is not None:
            wanted = cfg.query_positions.to(query.device)
            mask = torch.isin(abs_positions_all, wanted)
            sel_idx = torch.where(mask)[0]
        else:
            sel_idx = torch.arange(seq_len, device=query.device)
        if sel_idx.numel() == 0:
            return

        q_sel = query[:, :, sel_idx, :]
        pos_sel = abs_positions_all[sel_idx]

        weights = causal_attention_weights(q_sel, key, pos_sel)
        counts = tokens_to_mass(weights, list(cfg.mass_thresholds))
        counts_extra = tokens_to_mass_extra(
            weights,
            pos_sel,
            list(cfg.mass_thresholds),
            num_sink=cfg.num_sink,
            num_local=cfg.num_local,
        )
        ent = entropy(weights)
        lse = log_sum_exp_denominator(q_sel, key, pos_sel)
        sink = sink_mass(weights, num_sink=cfg.num_sink)
        prompt_mass, gen_mass = prompt_vs_generated_mass(weights, prompt_len=cfg.prompt_len)
        local_mass = {w: local_window_mass(weights, pos_sel, w) for w in cfg.local_windows}

        num_q_heads = weights.shape[1]
        for qi, pos in enumerate(pos_sel.tolist()):
            for h in range(num_q_heads):
                row: dict[str, Any] = {
                    "layer": layer_idx,
                    "head": h,
                    "position": int(pos),
                    "entropy": ent[0, h, qi].item(),
                    "effective_tokens": torch.exp(ent[0, h, qi]).item(),
                    "log_sum_exp": lse[0, h, qi].item(),
                    "sink_mass": sink[0, h, qi].item(),
                    "prompt_mass": prompt_mass[0, h, qi].item(),
                    "gen_mass": gen_mass[0, h, qi].item(),
                }
                for p in cfg.mass_thresholds:
                    row[f"tokens_to_{p}"] = counts[p][0, h, qi].item()
                    row[f"tokens_to_{p}_extra"] = counts_extra[p][0, h, qi].item()
                for w in cfg.local_windows:
                    row[f"local_mass_w{w}"] = local_mass[w][0, h, qi].item()
                self.rows.append(row)

    def install(self, model: PreTrainedModel) -> None:
        name = f"{ATTENTION_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model: PreTrainedModel) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    def clear(self) -> None:
        self.rows.clear()

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame(self.rows)
