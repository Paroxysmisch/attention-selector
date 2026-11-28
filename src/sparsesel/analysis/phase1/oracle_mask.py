"""Oracle masking engine (Phase 1 §4.1).

An `AttentionInterface`-registered backend computing exact attention
scores in float32 (chunked over query blocks to bound memory), then
attending only to a selected set of keys: sink (first `num_sink`) + local
(last `num_local`) + oracle top-k / top-p / none / dense, selected either
per query head or per KV head (ranking by probability mass summed over
the query heads sharing that KV head -- the realistic setting, since
bytes are read per KV head).

Absolute query positions are derived from `kv_len - seq_len` (as in
`capture/attention_capture.py`'s correctness test), not from
`cache_position`, because `cache_position` is consumed before the
attention-interface call in every architecture checked (Qwen3, Llama) and
is never forwarded into `**kwargs` -- see docs/decisions.md.

Three usage modes share this one engine; the difference is entirely in
how the caller invokes it, not in the engine's logic:
  - teacher-forced, all-sparse: one forward over the full sequence,
    `sparse_query_positions=None` (every row sparsified).
  - teacher-forced, single-step: one forward over the full sequence,
    `sparse_query_positions={set of absolute positions}` -- rows not in
    the set fall back to dense (full causal) attention.
  - decode (KV cache growth): call repeatedly via `model.generate()`;
    each call naturally has `seq_len == 1`, so it is the same per-row
    logic as the first mode, applied once per step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor
from transformers import AttentionInterface, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.gqa import expand_kv_heads

ATTENTION_FN_NAME = "sparsesel_oracle_mask"

SelectionRule = Literal["none", "topk", "topp", "dense"]
Granularity = Literal["per_query_head", "per_kv_head"]


@dataclass
class OracleMaskConfig:
    rule: SelectionRule = "topk"
    budget: int = 1024
    top_p: float = 0.95
    granularity: Granularity = "per_kv_head"
    num_sink: int = 128
    num_local: int = 128
    sparse_layers: set[int] | None = None  # None = every layer sparse
    sparse_query_positions: frozenset[int] | None = None  # None = every row sparse
    query_chunk_size: int = 256
    step_budget_fn: Callable[[int], int] | None = None  # absolute pos -> budget override
    log_positions: frozenset[int] = frozenset()  # absolute positions to log diagnostics for
    # Left-padded batched decode support (test 1.2b): both None (the
    # default) preserves every pre-existing test's behavior exactly,
    # since every mask computed below then has a leading size-1 batch
    # dim that broadcasts transparently. When a batch mixes prompt
    # lengths and gets left-padded for `generate()`, two things break
    # without these: (1) pad tokens are otherwise never excluded from
    # being attended to (nothing today looks at `attention_mask`), and
    # (2) "sink = first `num_sink` tokens" means the padded frame's
    # first `num_sink` *positions*, which for a short, heavily-padded
    # sequence can be entirely padding rather than real content. Only
    # `rule="topk"` honors these (`rule="topp"` is unused by 1.2b and
    # left as-is -- its budget plumbing has a separate, pre-existing
    # fixed-count inconsistency unrelated to padding, see `_topp_select`).
    key_valid: Tensor | None = None  # (batch, kv_len) bool, True = real (non-pad) token
    sink_offsets: Tensor | None = None  # (batch,) int, each sequence's leading pad count


@dataclass
class StepLog:
    layer_idx: int
    position: int
    captured_mass: float  # softmax mass of the selected set under the dense distribution
    selected_set_size: int
    attn_output_error: float  # ||sparse_out - dense_out|| / (||dense_out|| + eps), this row


@dataclass
class OracleMaskEngine:
    """Owns the registered attention fn and the diagnostic log.

    Usage:
        engine = OracleMaskEngine(OracleMaskConfig(rule="topk", budget=1024))
        engine.install(model)
        ... forward or generate ...
        engine.logs  # list[StepLog]
        engine.uninstall(model)
    """

    config: OracleMaskConfig
    logs: list[StepLog] = field(default_factory=list)
    _hook_handles: list[Any] = field(default_factory=list)
    _registered_name: str | None = None

    def _budget_for(self, position: int) -> int:
        cfg = self.config
        if cfg.step_budget_fn is not None:
            return cfg.step_budget_fn(position)
        return cfg.budget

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
        cfg = self.config
        layer_idx: int = getattr(module, "layer_idx", -1)
        sparse_here = cfg.rule != "dense" and (
            cfg.sparse_layers is None or layer_idx in cfg.sparse_layers
        )
        if not sparse_here:
            return sdpa_attention_forward(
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

        batch, num_q_heads, seq_len, head_dim = query.shape
        num_kv_heads = key.shape[1]
        kv_len = key.shape[2]
        num_kv_groups = max(1, num_q_heads // num_kv_heads)
        offset = kv_len - seq_len
        scale = scaling if scaling is not None else 1.0 / (head_dim**0.5)

        out = torch.empty(
            batch, num_q_heads, seq_len, head_dim, dtype=query.dtype, device=query.device
        )

        chunk = cfg.query_chunk_size
        for start in range(0, seq_len, chunk):
            end = min(start + chunk, seq_len)
            q_chunk = query[:, :, start:end, :]
            abs_positions = torch.arange(offset + start, offset + end, device=query.device)
            chunk_out = self._process_chunk(
                layer_idx, q_chunk, key, value, abs_positions, num_kv_groups, scale
            )
            out[:, :, start:end, :] = chunk_out

        # match `sdpa_attention_forward`'s output contract: (batch, seq, heads, dim),
        # not (batch, heads, seq, dim) -- the modeling code reshapes assuming the
        # former (`attn_output.reshape(*input_shape, -1)` with input_shape=(batch,seq)).
        return out.transpose(1, 2).contiguous().to(query.dtype), None

    def _process_chunk(
        self,
        layer_idx: int,
        q_chunk: Tensor,
        key: Tensor,
        value: Tensor,
        abs_positions: Tensor,
        num_kv_groups: int,
        scale: float,
    ) -> Tensor:
        cfg = self.config
        batch, num_q_heads, n_rows, head_dim = q_chunk.shape
        kv_len = key.shape[2]
        device = q_chunk.device

        k_exp = expand_kv_heads(key, num_q_heads).float()
        v_exp = expand_kv_heads(value, num_q_heads).float()
        q_f = q_chunk.float()

        scores = torch.einsum("bhqd,bhkd->bhqk", q_f, k_exp) * scale
        key_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
        causal_mask = key_idx > abs_positions.view(1, 1, -1, 1)
        if cfg.key_valid is not None:
            invalid_key = ~cfg.key_valid.to(device).view(batch, 1, 1, kv_len)
            causal_mask = causal_mask | invalid_key  # broadcasts to (batch, 1, n_rows, kv_len)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        dense_probs = torch.softmax(scores, dim=-1)
        if cfg.key_valid is not None:
            # a pad *query* row (only possible when key_valid is given --
            # a left-padded batch) has every key masked (itself included,
            # since it's invalid too), so softmax(-inf everywhere) is
            # 0/0 = NaN. We never use that row's output, but NaN must
            # not reach here anyway: once this row becomes a *key* at a
            # later layer, `0 * NaN = NaN` corrupts every real row's
            # attention output too, even though its weight there is
            # exactly 0. Zeroing is safe and has no effect on any row
            # that wasn't already all-masked.
            dense_probs = torch.nan_to_num(dense_probs, nan=0.0)

        is_sparse_row = torch.ones(n_rows, dtype=torch.bool, device=device)
        if cfg.sparse_query_positions is not None:
            pos_list = abs_positions.tolist()
            is_sparse_row = torch.tensor(
                [p in cfg.sparse_query_positions for p in pos_list], device=device
            )

        allowed = self._build_allowed_mask(
            dense_probs, abs_positions, kv_len, num_q_heads, num_kv_groups
        )
        # dense rows (not in sparse_query_positions) attend to everything causally visible
        row_allowed = torch.where(
            is_sparse_row.view(1, 1, -1, 1),
            allowed,
            ~causal_mask.expand(batch, num_q_heads, -1, -1),
        )

        masked_scores = scores.masked_fill(~row_allowed, float("-inf"))
        sparse_probs = torch.softmax(masked_scores, dim=-1)
        if cfg.key_valid is not None:
            sparse_probs = torch.nan_to_num(sparse_probs, nan=0.0)
        chunk_out = torch.einsum("bhqk,bhkd->bhqd", sparse_probs, v_exp)

        if cfg.log_positions:
            self._log_chunk(
                layer_idx, abs_positions, dense_probs, row_allowed, sparse_probs, v_exp, chunk_out
            )

        return chunk_out

    def _build_allowed_mask(
        self,
        dense_probs: Tensor,
        abs_positions: Tensor,
        kv_len: int,
        num_q_heads: int,
        num_kv_groups: int,
    ) -> Tensor:
        """(batch, num_q_heads, n_rows, kv_len) bool mask of allowed keys
        under the configured selection rule (sink + local + rule)."""
        cfg = self.config
        batch = dense_probs.shape[0]
        device = dense_probs.device
        n_rows = abs_positions.shape[0]

        key_idx = torch.arange(kv_len, device=device).view(1, 1, -1)  # (1, 1, kv_len)
        pos = abs_positions.view(1, -1, 1)  # (1, n_rows, 1)
        causal_visible = key_idx <= pos  # (1, n_rows, kv_len)

        if cfg.sink_offsets is not None:
            off = cfg.sink_offsets.to(device).view(batch, 1, 1)
            sink_mask = (key_idx >= off) & (key_idx < off + cfg.num_sink)  # (batch, 1, kv_len)
        else:
            sink_mask = key_idx < cfg.num_sink  # (1, 1, kv_len)
        local_mask = (key_idx <= pos) & (key_idx > pos - cfg.num_local)  # (1, n_rows, kv_len)
        fixed_mask = sink_mask | local_mask  # broadcasts to (batch_or_1, n_rows, kv_len)

        if cfg.key_valid is not None:
            key_valid = cfg.key_valid.to(device).view(batch, 1, kv_len)
            causal_visible = causal_visible & key_valid  # -> (batch, n_rows, kv_len)
            fixed_mask = fixed_mask & key_valid  # never mark a pad token "fixed"

        if cfg.rule == "none":
            allowed = fixed_mask & causal_visible
            return allowed.unsqueeze(1).expand(batch, num_q_heads, n_rows, kv_len)

        # rank candidates (excluding the fixed set) by probability mass.
        if cfg.granularity == "per_kv_head":
            num_q_heads = dense_probs.shape[1]
            num_kv_heads = num_q_heads // num_kv_groups
            # heads are grouped consecutively (q head h belongs to kv head
            # h // num_kv_groups), matching gqa.expand_kv_heads's repeat_interleave.
            grouped = dense_probs.view(batch, num_kv_heads, num_kv_groups, n_rows, kv_len).sum(
                dim=2
            )
            # one ranking per (batch, kv_head); broadcast back to all q heads in the group
            rank_probs = grouped.repeat_interleave(num_kv_groups, dim=1)
        else:
            rank_probs = dense_probs

        candidate_probs = rank_probs.masked_fill(fixed_mask.unsqueeze(1), 0.0).masked_fill(
            ~causal_visible.unsqueeze(1), float("-inf")
        )

        fixed_count = fixed_mask.sum(dim=-1)  # (batch_or_1, n_rows)

        if cfg.rule == "topk":
            base_budget = torch.tensor(
                [self._budget_for(int(p.item())) for p in abs_positions], device=device
            )  # (n_rows,)
            extra_budget = torch.clamp(base_budget - fixed_count, min=0)  # (batch_or_1, n_rows)
            allowed = self._topk_select(candidate_probs, extra_budget, kv_len)
        elif cfg.rule == "topp":
            if cfg.key_valid is not None or cfg.sink_offsets is not None:
                raise NotImplementedError(
                    "rule='topp' doesn't support key_valid/sink_offsets (padded batches) -- "
                    "not needed by any current caller; see OracleMaskConfig's docstring."
                )
            allowed = self._topp_select(candidate_probs, abs_positions, kv_len)
        else:  # pragma: no cover -- "dense" handled by caller before reaching here
            raise ValueError(f"unexpected rule for masking: {cfg.rule}")

        return allowed | fixed_mask.unsqueeze(1)

    def _topk_select(self, candidate_probs: Tensor, extra_budget: Tensor, kv_len: int) -> Tensor:
        """extra_budget: (n_rows,) in the unpadded case, (batch, n_rows)
        when key_valid/sink_offsets made it batch-dependent."""
        device = candidate_probs.device
        max_k = int(extra_budget.max().item()) if extra_budget.numel() else 0
        max_k = min(max_k, kv_len)
        shape = candidate_probs.shape
        allowed = torch.zeros(shape, dtype=torch.bool, device=device)
        if max_k <= 0:
            return allowed
        _, idx = torch.topk(candidate_probs, k=max_k, dim=-1)
        gathered = torch.gather(candidate_probs, -1, idx)
        b = extra_budget.shape[0] if extra_budget.dim() > 1 else 1
        n_rows = extra_budget.shape[-1]
        row_k = extra_budget.view(b, 1, n_rows, 1)
        rank = torch.arange(max_k, device=device).view(1, 1, 1, -1)
        keep = (rank < row_k) & gathered.isfinite() & (gathered > 0)
        allowed.scatter_(-1, idx, keep)
        return allowed

    def _topp_select(self, candidate_probs: Tensor, abs_positions: Tensor, kv_len: int) -> Tensor:
        cfg = self.config
        device = candidate_probs.device
        total = candidate_probs.masked_fill(~candidate_probs.isfinite(), 0.0).sum(
            dim=-1, keepdim=True
        )
        target = cfg.top_p * total.clamp(min=1e-12)

        sorted_p, sorted_idx = torch.sort(candidate_probs, dim=-1, descending=True)
        sorted_p = sorted_p.masked_fill(~sorted_p.isfinite(), 0.0)
        cum = torch.cumsum(sorted_p, dim=-1)
        reached = cum >= target
        counts = torch.argmax(reached.int(), dim=-1) + 1
        never = ~reached.any(dim=-1)
        counts = torch.where(never, torch.full_like(counts, kv_len), counts)

        budgets = torch.tensor(
            [self._budget_for(int(p.item())) for p in abs_positions], device=device
        ).view(1, 1, -1)
        fixed_count_placeholder = 0  # candidate_probs already excludes the fixed set
        counts = torch.minimum(counts, (budgets - fixed_count_placeholder).clamp(min=0))

        max_k = int(counts.max().item())
        allowed = torch.zeros_like(candidate_probs, dtype=torch.bool)
        if max_k <= 0:
            return allowed
        rank = torch.arange(max_k, device=device).view(1, 1, 1, -1)
        keep = rank < counts.unsqueeze(-1)
        idx = sorted_idx[..., :max_k]
        allowed.scatter_(-1, idx, keep)
        return allowed

    def _log_chunk(
        self,
        layer_idx: int,
        abs_positions: Tensor,
        dense_probs: Tensor,
        row_allowed: Tensor,
        sparse_probs: Tensor,
        v_exp: Tensor,
        sparse_out: Tensor,
    ) -> None:
        cfg = self.config
        dense_out = torch.einsum("bhqk,bhkd->bhqd", dense_probs, v_exp)
        for qi, pos in enumerate(abs_positions.tolist()):
            if pos not in cfg.log_positions:
                continue
            captured_mass = (
                dense_probs[0, :, qi, :]
                .masked_fill(~row_allowed[0, :, qi, :], 0.0)
                .sum(dim=-1)
                .mean()
                .item()
            )
            set_size = row_allowed[0, :, qi, :].any(dim=0).sum().item()
            err = (sparse_out[0, :, qi, :] - dense_out[0, :, qi, :]).norm()
            denom = dense_out[0, :, qi, :].norm() + 1e-8
            self.logs.append(
                StepLog(
                    layer_idx=layer_idx,
                    position=pos,
                    captured_mass=captured_mass,
                    selected_set_size=int(set_size),
                    attn_output_error=(err / denom).item(),
                )
            )

    def install(self, model: PreTrainedModel) -> None:
        name = f"{ATTENTION_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model: PreTrainedModel) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    def clear_logs(self) -> None:
        self.logs.clear()
