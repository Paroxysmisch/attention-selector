"""Test 1.7 -- phase-switch dynamics (§5.1.7): do attention needs
change at predictable moments?

Three parts, all on real Qwen3-8B traces generated with the (now
fixed, see docs/decisions.md) chat-template thinking-mode
`generate_trace`:

1. Event-aligned averages of entropy, k+_0.99, non-local mass, prompt
   mass, drift (d_t), and reuse recall R(1), in a ±256-token window
   around each boundary a trace has: prompt end/thinking start
   (every trace), thinking end (located by finding "</think>" in the
   decoded generation), turn boundaries (multi-turn traces only, via
   their recorded char offsets), and the fact-use step (phase-switch
   traces only -- operationally the same position as thinking end /
   answer start, since the brief gives no separate definition and the
   model needs the fact right when it starts composing the answer).
2. Needle visibility (phase-switch traces): mass on the planted-fact
   token span near the answer, oracle top-k membership at
   B in {512, 1024, 2048}, and how many steps before the answer that
   mass starts rising.
3. Detectability probes (scikit-learn logistic regression, CPU, no
   neural networks): predict a "retrieval event" (prompt mass above a
   threshold) 1/4/8 steps ahead from cheap features -- token class,
   next-token entropy, residual-stream norm change, previous
   non-local mass.

Two forward passes per trace, cheap and expensive:
  A. `OnlinePass` (§4.3, unchanged) over every `decode_stride`-th
     decode position, for the whole-trace entropy/k+_0.99/local-mass/
     prompt-mass curve the event-aligned averages and the detectability
     probes both draw from -- plus `output_hidden_states=True` on the
     same call (free: hidden states are produced by any forward
     regardless of attention backend) for the residual-norm feature.
  B. A boundary-window-only capture (query vectors, for d_t; causal
     attention weights, for R(1) and needle visibility) -- restricted
     to the small union of ±256-token windows around this trace's
     boundaries, not the whole trace, since that is the expensive part.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import Tensor
from transformers import AttentionInterface, PreTrainedTokenizerBase
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.analysis.phase1.concentration import GeneratedTrace, generate_trace
from sparsesel.analysis.phase1.drift import normalized_shift, prompt_baseline
from sparsesel.analysis.phase1.online_pass import OnlinePass, OnlinePassConfig
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json
from sparsesel.analysis.phase1.temporal_stability import _token_flags
from sparsesel.capture.oracle_stats import causal_attention_weights

ATTN_FN_NAME = "sparsesel_phase_switch_dynamics"

WINDOW_RADIUS = 256


@dataclass
class BoundaryEvent:
    kind: str  # "prompt_end" | "thinking_end" | "answer_start" | "turn_boundary" | "fact_use"
    position: int


@dataclass
class PhaseSwitchDynamicsConfig:
    layers: list[int]
    budget: int = 1024
    num_sink: int = 128
    num_local: int = 128
    needle_budgets: tuple[int, ...] = (512, 1024, 2048)
    decode_stride: int = 8
    prompt_sample_stride: int = 64
    window_radius: int = WINDOW_RADIUS
    retrieval_event_threshold: float = 0.1  # own addition, not pre-registered
    query_chunk_size: int = 128
    prompt_len: int = 0


def _build_items_with_meta(config: dict[str, Any]) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Like concentration.py's `_build_items`, but keeps the metadata
    (char-offset boundaries, planted-fact position) that test 1.7
    needs and the generic helper discards."""
    from transformers import AutoTokenizer

    from sparsesel.data.loaders import load_aime
    from sparsesel.data.multiturn import generate_multiturn_item, render_prompt
    from sparsesel.data.phase_switch import generate_phase_switch_item

    items: list[tuple[str, str, str, dict[str, Any]]] = []
    ds = config["datasets"]

    if "aime" in ds:
        aime_cfg = ds["aime"]
        aime_items = load_aime(aime_cfg["hf_id"], aime_cfg["revision"])[: aime_cfg["num_items"]]
        for i, item in enumerate(aime_items):
            items.append((f"aime_{i}", "aime", item["prompt"], {}))

    if "phase_switch" in ds:
        ps_cfg = ds["phase_switch"]
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        for i in range(ps_cfg["num_items"]):
            gi = generate_phase_switch_item(tokenizer, ps_cfg["target_tokens"], seed=i)
            items.append(
                (
                    f"phase_switch_{i}",
                    "phase_switch",
                    gi.prompt,
                    {
                        "fact_char_position": gi.fact_char_position,
                        "end_of_prompt_char_position": gi.end_of_prompt_char_position,
                        "fact_value": gi.fact_value,
                    },
                )
            )

    if "multiturn" in ds:
        mt_cfg = ds["multiturn"]
        for i in range(mt_cfg["num_items"]):
            mi = generate_multiturn_item(mt_cfg["num_filler_turns"], seed=i)
            items.append(
                (
                    f"multiturn_{i}",
                    "multiturn",
                    render_prompt(mi),
                    {"turn_char_boundaries": mi.turn_char_boundaries},
                )
            )

    return items


def _char_to_token_offset(tokenizer: PreTrainedTokenizerBase, text: str, char_pos: int) -> int:
    ids: list[int] = tokenizer(text[:char_pos], add_special_tokens=False)["input_ids"]  # type: ignore[assignment]
    return len(ids)


def locate_boundaries(
    trace: GeneratedTrace,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    meta: dict[str, Any],
) -> list[BoundaryEvent]:
    events = [BoundaryEvent("prompt_end", trace.prompt_len)]

    generated_ids = trace.input_ids[0, trace.prompt_len :].tolist()
    generated_text = tokenizer.decode(generated_ids)
    think_char = generated_text.find("</think>")
    thinking_end_pos: int | None = None
    if think_char >= 0:
        tok_offset = _char_to_token_offset(tokenizer, generated_text, think_char)
        thinking_end_pos = trace.prompt_len + tok_offset
        events.append(BoundaryEvent("thinking_end", thinking_end_pos))
        events.append(BoundaryEvent("answer_start", min(thinking_end_pos + 1, trace.total_len - 1)))

    if trace.dataset == "phase_switch":
        fact_pos = meta.get("fact_char_position")
        if fact_pos is not None and thinking_end_pos is not None:
            # the fact lives in the prompt; "fact use" is operationally
            # the answer-start event (brief gives no separate definition).
            events.append(BoundaryEvent("fact_use", thinking_end_pos))

    if trace.dataset == "multiturn":
        for b in meta.get("turn_char_boundaries", []):
            tok_offset = _char_to_token_offset(tokenizer, prompt, b)
            if 0 <= tok_offset < trace.prompt_len:
                events.append(BoundaryEvent("turn_boundary", tok_offset))

    return events


@dataclass
class WindowCapture:
    """Captures, at the union of boundary-window positions, the raw
    query vectors (for d_t) and causal attention weights (for R(1) and
    needle visibility), for the configured layer subset only."""

    config: PhaseSwitchDynamicsConfig
    window_positions: Tensor  # absolute positions needing full capture
    prompt_sample_positions: Tensor
    layer_query: dict[int, Tensor] = field(
        default_factory=dict
    )  # layer -> (n_window, heads, head_dim)
    layer_weights: dict[int, Tensor] = field(
        default_factory=dict
    )  # layer -> (heads, n_window, kv_len)
    layer_prompt_query: dict[int, Tensor] = field(
        default_factory=dict
    )  # layer -> (n_prompt, heads, head_dim)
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
            self._record(layer_idx, query, key)
        return out, None

    def _record(self, layer_idx: int, query: Tensor, key: Tensor) -> None:
        cfg = self.config
        seq_len = query.shape[2]
        kv_len = key.shape[2]
        offset = kv_len - seq_len
        abs_positions_all = torch.arange(offset, offset + seq_len, device=query.device)

        win_mask = torch.isin(abs_positions_all, self.window_positions.to(query.device))
        win_idx = torch.where(win_mask)[0]
        if win_idx.numel() > 0:
            pos_sel = abs_positions_all[win_idx]
            q_sel = query[0, :, win_idx, :].transpose(0, 1).detach().cpu()  # (n, heads, head_dim)
            self.layer_query[layer_idx] = q_sel
            num_q_heads = query.shape[1]
            num_kv_heads = key.shape[1]
            num_kv_groups = max(1, num_q_heads // num_kv_heads)
            chunk = cfg.query_chunk_size
            n = win_idx.numel()
            grouped_buf = torch.zeros(num_kv_heads, n, kv_len, dtype=torch.float32)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                q_chunk = query[:, :, win_idx[start:end], :]
                pos_chunk = pos_sel[start:end]
                w = causal_attention_weights(q_chunk, key, pos_chunk)
                grouped = w[0].view(num_kv_heads, num_kv_groups, end - start, kv_len).sum(dim=1)
                grouped_buf[:, start:end, :] = grouped.detach().cpu()
            self.layer_weights[layer_idx] = grouped_buf

        prompt_mask = torch.isin(abs_positions_all, self.prompt_sample_positions.to(query.device))
        prompt_idx = torch.where(prompt_mask)[0]
        if prompt_idx.numel() > 0:
            self.layer_prompt_query[layer_idx] = (
                query[0, :, prompt_idx, :].transpose(0, 1).detach().cpu()
            )

    def install(self, model) -> None:
        name = f"{ATTN_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]


def _fixed_and_candidate(
    w: Tensor, pos: Tensor, num_sink: int, num_local: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Returns (candidate with sink/local/non-causal zeroed, the
    boolean fixed (sink|local) mask, fixed_count per row)."""
    kv_len = w.shape[-1]
    device = w.device
    key_idx = torch.arange(kv_len, device=device).view(1, -1)
    posv = pos.view(-1, 1)
    sink_mask = key_idx < num_sink
    local_mask = (key_idx <= posv) & (key_idx > posv - num_local)
    causal_visible = key_idx <= posv
    fixed_mask = (sink_mask | local_mask) & causal_visible
    candidate = w.masked_fill(fixed_mask, 0.0).masked_fill(~causal_visible, 0.0)
    return candidate, fixed_mask, fixed_mask.sum(dim=-1)


def _topk_mask(candidate: Tensor, k_per_row: Tensor) -> Tensor:
    max_k = int(k_per_row.max().item()) if k_per_row.numel() else 0
    max_k = min(max_k, candidate.shape[-1])
    allowed = torch.zeros_like(candidate, dtype=torch.bool)
    if max_k <= 0:
        return allowed
    vals, idx = torch.topk(candidate, k=max_k, dim=-1)
    rank = torch.arange(max_k, device=candidate.device).view(1, -1)
    keep = (rank < k_per_row.view(-1, 1)) & (vals > 0)
    allowed.scatter_(-1, idx, keep)
    return allowed


def compute_d_t_and_r1(
    window: WindowCapture, window_positions: list[int], cfg: PhaseSwitchDynamicsConfig
) -> dict[int, dict[str, float]]:
    """Returns {position: {"d_t": ..., "r1": ...}}, averaged across the
    captured layer subset and (for d_t) across query heads."""
    pos_idx = {p: i for i, p in enumerate(window_positions)}
    d_t_sum: dict[int, float] = dict.fromkeys(window_positions, 0.0)
    d_t_n: dict[int, int] = dict.fromkeys(window_positions, 0)
    r1_sum: dict[int, float] = dict.fromkeys(window_positions, 0.0)
    r1_n: dict[int, int] = dict.fromkeys(window_positions, 0)

    for layer_idx in cfg.layers:
        if layer_idx not in window.layer_query or layer_idx not in window.layer_prompt_query:
            continue
        q_win = window.layer_query[layer_idx]  # (n, heads, head_dim)
        q_prompt = window.layer_prompt_query[layer_idx]  # (n_prompt, heads, head_dim)
        num_heads = q_win.shape[1]
        for h in range(num_heads):
            if q_prompt.shape[0] < 2:
                continue
            baseline = prompt_baseline(q_prompt[:, h, :].float())
            for i, p in enumerate(window_positions):
                d = normalized_shift(q_win[i, h, :].float(), baseline)
                d_t_sum[p] += d
                d_t_n[p] += 1

        if layer_idx not in window.layer_weights:
            continue
        buf = window.layer_weights[layer_idx]  # (kv_heads, n, kv_len)
        pos_t = torch.tensor(window_positions)
        # R(1) is explicitly scoped to "excluding sink and local" per
        # the brief's own definition of S_t (same convention as test
        # 1.4) -- s_mask intentionally does *not* OR the fixed mask
        # back in here, unlike the needle-visibility check below.
        candidate, _fixed_mask, fixed = _fixed_and_candidate(
            buf, pos_t, cfg.num_sink, cfg.num_local
        )
        extra_budget = (cfg.budget - fixed).clamp(min=0)
        s_mask = _topk_mask(candidate, extra_budget)
        for i, p in enumerate(window_positions):
            if p + 1 not in pos_idx:
                continue
            j = pos_idx[p + 1]
            numerator = (buf[:, j, :] * s_mask[:, i, :].float()).sum(dim=-1)  # (kv_heads,)
            size_i = s_mask[:, i, :].sum(dim=-1)
            candidate_j = candidate[:, j, :]
            max_k = int(size_i.max().item())
            if max_k <= 0:
                continue
            vals, _ = torch.topk(candidate_j, k=min(max_k, candidate_j.shape[-1]), dim=-1)
            rank = torch.arange(vals.shape[-1]).view(1, -1)
            keep = rank < size_i.view(-1, 1)
            denom = (vals * keep).sum(dim=-1)
            r = torch.where(
                denom > 1e-9,
                numerator / denom.clamp(min=1e-9),
                torch.full_like(denom, float("nan")),
            )
            valid = r[~torch.isnan(r)]
            if valid.numel():
                r1_sum[p] += float(valid.mean().item())
                r1_n[p] += 1

    out: dict[int, dict[str, float]] = {}
    for p in window_positions:
        out[p] = {
            "d_t": d_t_sum[p] / d_t_n[p] if d_t_n[p] else float("nan"),
            "r1": r1_sum[p] / r1_n[p] if r1_n[p] else float("nan"),
        }
    return out


def analyze_trace(
    model,
    tokenizer: PreTrainedTokenizerBase,
    trace: GeneratedTrace,
    prompt: str,
    meta: dict[str, Any],
    cfg: PhaseSwitchDynamicsConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    cfg = PhaseSwitchDynamicsConfig(**{**cfg.__dict__, "prompt_len": trace.prompt_len})
    events = locate_boundaries(trace, tokenizer, prompt, meta)

    # Pass A: whole-trace OnlinePass + hidden states (cheap, every decode_stride-th position)
    decode_positions = list(range(trace.prompt_len, trace.total_len, cfg.decode_stride))
    pos_tensor = torch.tensor(decode_positions, dtype=torch.long)
    op_cfg = OnlinePassConfig(prompt_len=trace.prompt_len, query_positions=pos_tensor, layers=None)
    op = OnlinePass(op_cfg)
    op.install(model)
    try:
        with torch.no_grad():
            out = model(trace.input_ids.to(model.device), output_hidden_states=True)
    finally:
        op.uninstall(model)
    whole_df = op.to_dataframe()
    hidden = out.hidden_states[-1][0].float().cpu()  # (seq_len, hidden)
    resid_norm = hidden.norm(dim=-1)  # (seq_len,)

    whole_df = (
        whole_df.groupby("position")
        .agg(
            entropy=("entropy", "mean"),
            tokens_to_0_99_extra=("tokens_to_0.99_extra", "mean"),
            local_mass_w128=("local_mass_w128", "mean"),
            prompt_mass=("prompt_mass", "mean"),
        )
        .reset_index()
    )
    whole_df["non_local_mass"] = 1.0 - whole_df["local_mass_w128"]
    whole_df["resid_norm"] = whole_df["position"].map(lambda p: float(resid_norm[p].item()))
    whole_df["resid_norm_delta"] = whole_df["resid_norm"].diff()
    whole_df["trace_id"] = trace.trace_id
    whole_df["dataset"] = trace.dataset

    # detectability-probe features/labels, computed here while
    # trace.input_ids is in scope (not persisted separately).
    flags = _token_flags(tokenizer, trace.input_ids, whole_df["position"].tolist())
    whole_df = whole_df.merge(flags, on="position", how="left")
    whole_df = whole_df.sort_values("position").reset_index(drop=True)
    whole_df["prev_non_local_mass"] = whole_df["non_local_mass"].shift(1)
    for horizon in (1, 4, 8):
        # retrieval event = future non-local mass spike above a fixed
        # threshold (own addition, not pre-registered -- see docs/decisions.md)
        whole_df[f"label_h{horizon}"] = whole_df["non_local_mass"].shift(-horizon) > 0.1

    # Pass B: boundary windows only
    window_positions_set: set[int] = set()
    for ev in events:
        for off in range(-cfg.window_radius, cfg.window_radius + 1):
            p = ev.position + off
            if 0 <= p < trace.total_len:
                window_positions_set.add(p)
    # +1 neighbor for R(1)
    for p in list(window_positions_set):
        if p + 1 < trace.total_len:
            window_positions_set.add(p + 1)
    window_positions = sorted(window_positions_set)
    window_tensor = torch.tensor(window_positions, dtype=torch.long)

    prompt_sample = list(range(0, trace.prompt_len, cfg.prompt_sample_stride))
    prompt_sample_tensor = (
        torch.tensor(prompt_sample, dtype=torch.long)
        if prompt_sample
        else torch.tensor([], dtype=torch.long)
    )

    window = WindowCapture(cfg, window_tensor, prompt_sample_tensor)
    window.install(model)
    try:
        with torch.no_grad():
            model(trace.input_ids.to(model.device))
    finally:
        window.uninstall(model)

    d_t_r1 = compute_d_t_and_r1(window, window_positions, cfg)

    event_rows: list[dict[str, Any]] = []
    whole_lookup = whole_df.set_index("position").to_dict(orient="index")
    for ev in events:
        for off in range(-cfg.window_radius, cfg.window_radius + 1):
            p = ev.position + off
            if p not in d_t_r1:
                continue
            base = {
                "trace_id": trace.trace_id,
                "dataset": trace.dataset,
                "boundary_kind": ev.kind,
                "boundary_position": ev.position,
                "offset": off,
                "position": p,
                "d_t": d_t_r1[p]["d_t"],
                "r1": d_t_r1[p]["r1"],
            }
            nearest = whole_lookup.get(p)
            if nearest is None:
                # fall back to nearest sampled whole-trace position
                candidates = [q for q in whole_lookup if abs(q - p) <= cfg.decode_stride]
                if candidates:
                    nearest = whole_lookup[min(candidates, key=lambda q: abs(q - p))]
            if nearest is not None:
                base.update(
                    {
                        "entropy": nearest.get("entropy"),
                        "k99_extra": nearest.get("tokens_to_0_99_extra"),
                        "non_local_mass": nearest.get("non_local_mass"),
                        "prompt_mass": nearest.get("prompt_mass"),
                    }
                )
            event_rows.append(base)
    event_df = pd.DataFrame(event_rows)

    needle: dict[str, Any] = {}
    if trace.dataset == "phase_switch" and meta.get("fact_char_position") is not None:
        needle = compute_needle_visibility(
            trace, tokenizer, prompt, meta, window, window_positions, cfg
        )

    return whole_df, event_df, needle


def compute_needle_visibility(
    trace: GeneratedTrace,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    meta: dict[str, Any],
    window: WindowCapture,
    window_positions: list[int],
    cfg: PhaseSwitchDynamicsConfig,
) -> dict[str, Any]:
    fact_start_tok = _char_to_token_offset(tokenizer, prompt, meta["fact_char_position"])
    fact_value_tokens: list[int] = tokenizer(meta["fact_value"], add_special_tokens=False)[
        "input_ids"
    ]  # type: ignore[assignment]
    fact_span = (fact_start_tok, fact_start_tok + max(1, len(fact_value_tokens)))

    answer_events = list(window_positions)
    thinking_end_candidates = [p for p in window_positions if p >= trace.prompt_len]
    if not thinking_end_candidates:
        return {}
    answer_pos = min(thinking_end_candidates)

    pos_idx = {p: i for i, p in enumerate(answer_events)}
    mass_by_pos: dict[int, float] = {}
    membership: dict[int, dict[int, bool]] = {}
    for layer_idx in cfg.layers:
        if layer_idx not in window.layer_weights:
            continue
        buf = window.layer_weights[layer_idx]  # (kv_heads, n, kv_len)
        # buf is grouped (summed over num_kv_groups query heads), so
        # each row sums to ~num_kv_groups, not 1 -- normalize by the
        # row's own total for a true mass fraction (see the identical
        # fix in cross_layer_overlap.py's compute_cross_layer_recall).
        row_total = buf.sum(dim=-1).clamp(min=1e-9)  # (kv_heads, n)
        span_mass = (buf[:, :, fact_span[0] : fact_span[1]].sum(dim=-1) / row_total).mean(
            dim=0
        )  # (n,)
        for p in window_positions:
            i = pos_idx[p]
            mass_by_pos[p] = mass_by_pos.get(p, 0.0) + float(span_mass[i].item())

        pos_t = torch.tensor(window_positions)
        candidate, fixed_mask, fixed = _fixed_and_candidate(buf, pos_t, cfg.num_sink, cfg.num_local)
        if answer_pos in pos_idx:
            ai = pos_idx[answer_pos]
            # "in the oracle top-k at B" means within the *full*
            # deployed selection (sink+local+extra -- B includes
            # sink+local per §4.1), not just the extra-ranked portion:
            # a fact trivially inside the sink/local window is still
            # visible under budget B, so check that too.
            # fixed_mask is (n, kv_len) -- sink/local depend only on
            # position and key index, not on head, so there's no head
            # dim to index here (unlike candidate/buf, which are
            # (kv_heads, n, kv_len)).
            fact_in_fixed = bool(fixed_mask[ai, fact_span[0] : fact_span[1]].any().item())
            for b in cfg.needle_budgets:
                extra = max(0, b - int(fixed[ai].item()))
                vals, idx = torch.topk(
                    candidate[:, ai, :], k=min(extra, candidate.shape[-1]), dim=-1
                )
                in_topk = fact_in_fixed or any(
                    fact_span[0] <= int(ix) < fact_span[1]
                    for head_idx in idx
                    for ix in head_idx.tolist()
                )
                membership.setdefault(b, {})[layer_idx] = in_topk

    n_layers_recorded = sum(1 for ly in cfg.layers if ly in window.layer_weights)
    if n_layers_recorded:
        for p in mass_by_pos:
            mass_by_pos[p] /= n_layers_recorded

    # steps before answer where mass first exceeds a fixed threshold
    pre_answer = sorted(p for p in mass_by_pos if p <= answer_pos)
    rising_at: int | None = None
    for p in pre_answer:
        if mass_by_pos[p] > 0.02:  # own-addition threshold, see docs/decisions.md
            rising_at = answer_pos - p
            break

    return {
        "trace_id": trace.trace_id,
        "fact_span": list(fact_span),
        "answer_position": answer_pos,
        "mass_by_offset": {str(p - answer_pos): v for p, v in sorted(mass_by_pos.items())},
        "in_topk_by_budget": {
            str(b): any(membership.get(b, {}).values()) for b in cfg.needle_budgets
        },
        "steps_before_answer_mass_rises": rising_at,
    }


def fit_detectability_probes(detect_df: pd.DataFrame) -> dict[str, Any]:
    if len(detect_df) < 50:
        return {}
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    features = [
        "entropy",
        "is_digit",
        "is_reflection",
        "is_newline",
        "resid_norm_delta",
        "prev_non_local_mass",
    ]
    results: dict[str, Any] = {}
    for horizon in (1, 4, 8):
        label_col = f"label_h{horizon}"
        sub = detect_df.dropna(subset=[*features, label_col])
        if len(sub) < 50 or sub[label_col].nunique() < 2:
            results[str(horizon)] = {"n": int(len(sub)), "auroc": None}
            continue
        x = sub[features].astype(float).to_numpy()
        y = sub[label_col].astype(int).to_numpy()
        clf = LogisticRegression(max_iter=1000)
        clf.fit(x, y)
        probs = clf.predict_proba(x)[:, 1]
        auroc = float(roc_auc_score(y, probs))

        rng = np.random.default_rng(0)
        boots = []
        n = len(y)
        for _ in range(500):
            idx = rng.integers(0, n, n)
            if len(set(y[idx].tolist())) < 2:
                continue
            boots.append(roc_auc_score(y[idx], probs[idx]))
        ci = (
            (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else None
        )
        results[str(horizon)] = {"n": int(len(sub)), "auroc": auroc, "auroc_ci95": ci}
    return results


def aggregate_phase_switch_dynamics(
    event_df: pd.DataFrame, needle_results: list[dict[str, Any]], probe_results: dict[str, Any]
) -> dict[str, Any]:
    if len(event_df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    curves: dict[str, Any] = {}
    for kind in event_df["boundary_kind"].unique():
        sub = event_df[event_df["boundary_kind"] == kind]
        by_offset = (
            sub.groupby("offset")[
                ["entropy", "k99_extra", "non_local_mass", "prompt_mass", "d_t", "r1"]
            ]
            .mean()
            .reset_index()
        )
        curves[kind] = by_offset.to_dict(orient="records")

    return {
        "n_traces": int(event_df["trace_id"].nunique()),
        "n_rows": int(len(event_df)),
        "boundary_kinds": sorted(event_df["boundary_kind"].unique().tolist()),
        "event_aligned_curves": curves,
        "needle_visibility": needle_results,
        "detectability_probes": probe_results,
    }


def run_phase_switch_dynamics_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(config_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    completed_path = run_dir / "completed.json"
    completed: dict[str, str] = (
        json.loads(completed_path.read_text()) if completed_path.exists() else {}
    )

    timer = RunTimer()
    with timer.stage("load_model"):
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        model = AutoModelForCausalLM.from_pretrained(
            config["model_hf_id"], torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")  # type: ignore[assignment]
        model.eval()

    cfg = PhaseSwitchDynamicsConfig(
        layers=config["layers"],
        budget=config["budget"],
        num_sink=config["num_sink"],
        num_local=config["num_local"],
        decode_stride=config.get("decode_stride", 8),
    )

    with timer.stage("build_items"):
        items = _build_items_with_meta(config)

    needle_results: list[dict[str, Any]] = []
    with timer.stage("generate_and_analyze"):
        for trace_id, dataset, prompt, meta in items:
            if trace_id in completed:
                continue
            trace = generate_trace(
                model,
                tokenizer,
                prompt,
                trace_id=trace_id,
                dataset=dataset,
                max_new_tokens=config["max_new_tokens"],
            )
            whole_df, event_df, needle = analyze_trace(model, tokenizer, trace, prompt, meta, cfg)
            whole_df.to_parquet(raw_dir / f"{trace_id}_whole.parquet")
            event_df.to_parquet(raw_dir / f"{trace_id}_event.parquet")
            if needle:
                (raw_dir / f"{trace_id}_needle.json").write_text(json.dumps(needle, indent=2))
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        whole_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_whole.parquet"))]
        event_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_event.parquet"))]
        event_df = pd.concat(event_all, ignore_index=True) if event_all else pd.DataFrame()
        for p in sorted(raw_dir.glob("*_needle.json")):
            needle_results.append(json.loads(p.read_text()))

        probe_results: dict[str, Any] = {}
        if whole_all:
            combined = pd.concat(whole_all, ignore_index=True)
            probe_results = fit_detectability_probes(combined)

        agg = aggregate_phase_switch_dynamics(event_df, needle_results, probe_results)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
