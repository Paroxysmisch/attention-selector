"""Attention-capture backend.

Registers a custom attention function through `transformers.AttentionInterface`
so it sits exactly where SDPA/flash would: it sees q/k *after* Qwen3's
per-head q/k normalisation and *after* RoPE, and v with no normalisation
applied (§4.2). A forward hook on `self_attn` would not see this because
q/k-norm and RoPE both happen inside `Qwen3Attention.forward`, before the
attention interface is invoked (verified against the installed
`transformers==4.55.4` source: `Qwen3Attention.forward` calls `self.q_norm`,
`self.k_norm`, then `apply_rotary_pos_emb`, then updates the KV cache, and
only then dispatches to `ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]`).

A separate forward pre-hook on each decoder layer captures the residual
stream input to that layer (`hidden_states` before `input_layernorm`) and
the token positions (`position_ids`/`cache_position`), which *are* visible
to a hook since they are decoder-layer inputs, not internal to attention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from transformers import AttentionInterface, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward

ATTENTION_FN_NAME = "sparsesel_capture"


@dataclass
class LayerCapture:
    """Captured tensors for one layer, one forward call."""

    layer_idx: int
    query: Tensor  # (batch, num_q_heads, seq_len, head_dim) -- post q_norm + RoPE
    key: Tensor  # (batch, num_kv_heads, kv_len, head_dim) -- post k_norm + RoPE, incl. cache
    value: Tensor  # (batch, num_kv_heads, kv_len, head_dim) -- raw v_proj, incl. cache
    attn_output: Tensor  # (batch, seq_len, num_q_heads, head_dim) -- the model's own output
    num_key_value_groups: int
    sliding_window: int | None = None


@dataclass
class ResidualCapture:
    layer_idx: int
    hidden_states: Tensor  # residual-stream input to this layer, before input_layernorm
    position_ids: Tensor | None
    cache_position: Tensor | None


@dataclass
class AttentionCapture:
    """Owns the capture buffers and the registered attention/hook callbacks.

    Usage:
        cap = AttentionCapture(layers_to_capture={0, 1, 14, 27})
        cap.install(model)
        ... run forward ...
        cap.layer_captures[0]  # list of LayerCapture, one per forward call
        cap.uninstall(model)
    """

    layers_to_capture: set[int]
    layer_captures: dict[int, list[LayerCapture]] = field(default_factory=dict)
    residual_captures: dict[int, list[ResidualCapture]] = field(default_factory=dict)
    _hook_handles: list[Any] = field(default_factory=list)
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
        attn_output, _ = sdpa_attention_forward(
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
        layer_idx = getattr(module, "layer_idx", None)
        if layer_idx in self.layers_to_capture:
            self.layer_captures.setdefault(layer_idx, []).append(
                LayerCapture(
                    layer_idx=layer_idx,
                    query=query.detach().clone(),
                    key=key.detach().clone(),
                    value=value.detach().clone(),
                    attn_output=attn_output.detach().clone(),
                    num_key_value_groups=getattr(module, "num_key_value_groups", 1),
                    sliding_window=kwargs.get("sliding_window"),
                )
            )
        return attn_output, None

    def _make_layer_prehook(self, layer_idx: int):
        def _hook(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
            if layer_idx not in self.layers_to_capture:
                return
            hidden_states: Tensor | None = kwargs.get("hidden_states", args[0] if args else None)
            assert hidden_states is not None, "decoder layer called without hidden_states"
            self.residual_captures.setdefault(layer_idx, []).append(
                ResidualCapture(
                    layer_idx=layer_idx,
                    hidden_states=hidden_states.detach().clone(),
                    position_ids=kwargs.get("position_ids"),
                    cache_position=kwargs.get("cache_position"),
                )
            )

        return _hook

    def install(self, model: PreTrainedModel) -> None:
        """Register the capture attention fn and residual-stream hooks."""
        name = f"{ATTENTION_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

        decoder_layers = _find_decoder_layers(model)
        for idx, layer in enumerate(decoder_layers):
            if idx in self.layers_to_capture:
                handle = layer.register_forward_pre_hook(
                    self._make_layer_prehook(idx), with_kwargs=True
                )
                self._hook_handles.append(handle)

    def uninstall(self, model: PreTrainedModel) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    def clear(self) -> None:
        self.layer_captures.clear()
        self.residual_captures.clear()


def _find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate the list of decoder layers, e.g. `model.model.layers`."""
    for attr_path in ("model.layers", "layers"):
        obj: Any = model
        try:
            for part in attr_path.split("."):
                obj = getattr(obj, part)
            if isinstance(obj, torch.nn.ModuleList):
                return list(obj)
        except AttributeError:
            continue
    raise ValueError(f"Could not find decoder layers on model {type(model)}")
