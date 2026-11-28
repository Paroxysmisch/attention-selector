"""Test 1.4 -- temporal stability (§5.1.4): does the oracle top-k
selection change smoothly across decode steps, or in jumps?

For each (layer, KV head), the oracle top-k set at step t (per KV
head, excluding sink + local, same ranking convention as
`oracle_mask.py`) is compared against the true distribution at step
t + Δ via the reuse recall

    R(Δ) = sum_{s in S_t} a_{t+Δ}(s)  /  max_{|S|=|S_t|} sum_{s in S} a_{t+Δ}(s)

The denominator is the best achievable same-size set drawn from
t+Δ's *own* non-sink/non-local candidate pool -- the same restriction
used to build S_t in the first place, so the comparison is apples to
apples rather than against an unrestricted set that would trivially
favor sink/local tokens.

This needs the *full* per-row distribution over every key, for every
consecutive decode position (not the scalar reductions `online_pass.py`
produces) -- `causal_attention_weights` (the same primitive
`online_pass.py` uses internally) gives that per query-head; this
module reduces it to per-KV-head (grouped-sum over the query heads in
each group, matching every other oracle-ranking convention in this
codebase) and keeps the full (kv_len,) row so later cross-position
comparisons are possible. Only a *subset* of layers is recorded in
full (the brief allows "all layers or a configurable subset"; given
1.8's finding that sensitivity is front-loaded and decays with depth,
the default subset spans the full depth with more weight near the
front) -- for every other layer, this is a plain dense forward.

Scope note on "align with phase boundaries" (§5.1.4 method): this
module only checks alignment with the one boundary available on every
trace regardless of dataset -- the prompt/generation boundary
(`trace.prompt_len`) -- plus reflection-token alignment via decoded
token text. The richer phase-switch/multi-turn-specific fact and turn
boundaries get their own proper event alignment in test 1.7, which
already owns that metadata plumbing; duplicating it here would be
scope creep on a test whose main question is the R(Δ) decay curve,
not boundary detection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch import Tensor
from transformers import AttentionInterface, PreTrainedTokenizerBase
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json
from sparsesel.capture.oracle_stats import causal_attention_weights

ATTN_FN_NAME = "sparsesel_temporal_stability"

DEFAULT_DELTAS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
_REFLECTION_MARKERS = ("wait", "but", "alternatively")


@dataclass
class TemporalStabilityConfig:
    layers: list[int]
    deltas: tuple[int, ...] = DEFAULT_DELTAS
    anchor_stride: int = (
        8  # for delta>1 R(Δ) curves; delta=1 is always dense (needed for change points)
    )
    change_point_r1_threshold: float = 0.7  # own addition -- not pre-registered, see LOG.md
    budget: int = 1024
    num_sink: int = 128
    num_local: int = 128
    query_chunk_size: int = 256
    prompt_len: int = 0


@dataclass
class TemporalStabilityCapture:
    """Dense passthrough that additionally records the full per-KV-head
    causal attention distribution at every decode-region row, for the
    configured layer subset only."""

    config: TemporalStabilityConfig
    layer_dists: dict[int, tuple[Tensor, Tensor]] = field(
        default_factory=dict
    )  # layer -> (pos, (kv_heads, n, kv_len))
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
        decode_mask = abs_positions_all >= cfg.prompt_len
        sel_idx = torch.where(decode_mask)[0]
        if sel_idx.numel() == 0:
            return
        pos_sel = abs_positions_all[sel_idx]

        num_q_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        num_kv_groups = max(1, num_q_heads // num_kv_heads)
        n = sel_idx.numel()
        buf = torch.zeros(num_kv_heads, n, kv_len, dtype=torch.float32)

        chunk = cfg.query_chunk_size
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            q_chunk = query[:, :, sel_idx[start:end], :]
            pos_chunk = pos_sel[start:end]
            w = causal_attention_weights(q_chunk, key, pos_chunk)  # (1, num_q_heads, c, kv_len)
            grouped = w.view(1, num_kv_heads, num_kv_groups, end - start, kv_len).sum(dim=2)
            buf[:, start:end, :] = grouped[0].detach().cpu()

        self.layer_dists[layer_idx] = (pos_sel.cpu(), buf)

    def install(self, model) -> None:
        name = f"{ATTN_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]


def _candidate_probs_and_fixed_count(
    w: Tensor, pos: Tensor, num_sink: int, num_local: int
) -> tuple[Tensor, Tensor]:
    """w: (n, kv_len) grouped attention weights. Returns (candidate_probs
    with sink/local/non-causal zeroed, fixed_count per row)."""
    kv_len = w.shape[-1]
    device = w.device
    key_idx = torch.arange(kv_len, device=device).view(1, -1)
    posv = pos.view(-1, 1)
    sink_mask = key_idx < num_sink
    local_mask = (key_idx <= posv) & (key_idx > posv - num_local)
    causal_visible = key_idx <= posv
    fixed_mask = (sink_mask | local_mask) & causal_visible
    candidate = w.masked_fill(fixed_mask, 0.0).masked_fill(~causal_visible, 0.0)
    return candidate, fixed_mask.sum(dim=-1)


def _topk_mask(candidate: Tensor, k_per_row: Tensor) -> Tensor:
    """candidate: (n, kv_len); k_per_row: (n,) ints >= 0. Returns a bool
    mask of the top-k_per_row[i] entries of row i."""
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


def _best_same_size_mass(candidate: Tensor, sizes: Tensor) -> Tensor:
    """candidate: (n, kv_len); sizes: (n,) ints. Returns, per row, the
    sum of the top-`sizes[i]` values of that row."""
    max_k = int(sizes.max().item()) if sizes.numel() else 0
    max_k = min(max_k, candidate.shape[-1])
    if max_k <= 0:
        return torch.zeros(candidate.shape[0], device=candidate.device)
    vals, _ = torch.topk(candidate, k=max_k, dim=-1)
    rank = torch.arange(max_k, device=candidate.device).view(1, -1)
    keep = rank < sizes.view(-1, 1)
    return (vals * keep).sum(dim=-1)


def compute_r_delta_for_head(
    w: Tensor, pos: Tensor, cfg: TemporalStabilityConfig, device: torch.device
) -> dict[int, Tensor]:
    """w: (n, kv_len) one KV head's full distributions over all decode
    rows. Returns {delta: tensor of R values, one per valid anchor}."""
    w = w.to(device)
    pos = pos.to(device)
    n = w.shape[0]
    candidate, fixed_count = _candidate_probs_and_fixed_count(w, pos, cfg.num_sink, cfg.num_local)
    extra_budget = (cfg.budget - fixed_count).clamp(min=0)
    s_mask = _topk_mask(candidate, extra_budget)
    sizes = s_mask.sum(dim=-1)

    out: dict[int, Tensor] = {}
    for delta in cfg.deltas:
        if delta >= n:
            continue
        anchors = torch.arange(0, n - delta, cfg.anchor_stride if delta > 1 else 1, device=device)
        j = anchors + delta
        numerator = (w[j] * s_mask[anchors].float()).sum(dim=-1)
        denom = _best_same_size_mass(candidate[j], sizes[anchors])
        r = torch.where(
            denom > 1e-9, numerator / denom.clamp(min=1e-9), torch.full_like(denom, float("nan"))
        )
        out[delta] = r.cpu()
    return out


def _token_flags(
    tokenizer: PreTrainedTokenizerBase, input_ids: Tensor, positions: list[int]
) -> pd.DataFrame:
    rows = []
    ids = input_ids[0].tolist()
    for pos in positions:
        tok_id = ids[pos]
        tok_text = tokenizer.decode([tok_id])
        stripped = tok_text.strip().lower()
        window_text = tokenizer.decode(ids[pos : min(pos + 4, len(ids))])
        rows.append(
            {
                "position": pos,
                "token_text": tok_text,
                "is_newline": "\n" in tok_text,
                "is_reflection": any(m in stripped for m in _REFLECTION_MARKERS),
                "is_digit": any(c.isdigit() for c in tok_text),
                "is_think_end": window_text.strip().startswith("</think>"),
            }
        )
    return pd.DataFrame(rows)


def analyze_trace(
    model,
    tokenizer: PreTrainedTokenizerBase,
    trace: GeneratedTrace,
    cfg: TemporalStabilityConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (rdelta_df, position_df):
    - rdelta_df: one row per (layer, delta), median/IQR of R(delta)
      collapsed across KV heads and anchors for this trace.
    - position_df: one row per decode position, R(1) averaged across
      the configured layers and KV heads, plus token-type flags and
      distance to the prompt/generation boundary -- for change-point
      detection.
    """
    cfg = TemporalStabilityConfig(**{**cfg.__dict__, "prompt_len": trace.prompt_len})
    capture = TemporalStabilityCapture(cfg)
    capture.install(model)
    try:
        with torch.no_grad():
            model(trace.input_ids.to(model.device))
    finally:
        capture.uninstall(model)

    device = model.device
    rdelta_rows: list[dict[str, Any]] = []
    r1_by_layer: dict[int, Tensor] = {}
    pos_by_layer: dict[int, Tensor] = {}

    for layer_idx, (pos, buf) in capture.layer_dists.items():
        num_kv_heads = buf.shape[0]
        per_head_r: dict[int, list[Tensor]] = {d: [] for d in cfg.deltas}
        for h in range(num_kv_heads):
            r_by_delta = compute_r_delta_for_head(buf[h], pos, cfg, device)
            for d, r in r_by_delta.items():
                per_head_r[d].append(r)
        for d, rs in per_head_r.items():
            if not rs:
                continue
            allr = torch.cat(rs)
            valid = allr[~torch.isnan(allr)]
            if valid.numel() == 0:
                continue
            q25, q75 = torch.quantile(valid, torch.tensor([0.25, 0.75])).tolist()
            rdelta_rows.append(
                {
                    "trace_id": trace.trace_id,
                    "dataset": trace.dataset,
                    "layer": layer_idx,
                    "delta": d,
                    "median_r": float(valid.median().item()),
                    "q25_r": float(q25),
                    "q75_r": float(q75),
                    "n": int(valid.numel()),
                }
            )
        if 1 in per_head_r and per_head_r[1]:
            stacked = torch.stack(per_head_r[1])  # (num_kv_heads, n-1)
            r1_mean = stacked.nanmean(dim=0)
            r1_by_layer[layer_idx] = r1_mean
            pos_by_layer[layer_idx] = pos[:-1]  # anchors for delta=1, dense stride

    rdelta_df = pd.DataFrame(rdelta_rows)

    position_rows: list[dict[str, Any]] = []
    if r1_by_layer:
        ref_layer = next(iter(pos_by_layer))
        ref_positions = pos_by_layer[ref_layer].tolist()
        stacked_r1 = torch.stack([r1_by_layer[ly] for ly in r1_by_layer])  # (n_layers_recorded, n)
        avg_r1 = stacked_r1.nanmean(dim=0).tolist()
        flags = _token_flags(tokenizer, trace.input_ids, ref_positions)
        flags["avg_r1"] = avg_r1
        flags["dist_to_prompt_end"] = [p - trace.prompt_len for p in ref_positions]
        flags["trace_id"] = trace.trace_id
        flags["dataset"] = trace.dataset
        flags["is_change_point"] = flags["avg_r1"] < cfg.change_point_r1_threshold
        position_rows = flags.to_dict(orient="records")

    position_df = pd.DataFrame(position_rows)
    return rdelta_df, position_df


def aggregate_temporal_stability(
    rdelta_df: pd.DataFrame, position_df: pd.DataFrame, num_layers: int
) -> dict[str, Any]:
    if len(rdelta_df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    by_layer_delta = rdelta_df.groupby(["layer", "delta"])["median_r"].median().reset_index()
    curves = {
        int(layer): (
            by_layer_delta[by_layer_delta["layer"] == layer]  # type: ignore[assignment]
            .sort_values("delta")[["delta", "median_r"]]  # type: ignore[call-overload]
            .to_dict(orient="records")
        )
        for layer in sorted(by_layer_delta["layer"].unique())
    }

    # reuse horizon delta*: largest delta with median R >= 0.95, per layer
    reuse_horizon: dict[str, int | None] = {}
    for layer, rows in curves.items():
        ok = [r["delta"] for r in rows if r["median_r"] >= 0.95]
        reuse_horizon[str(layer)] = max(ok) if ok else None

    change_point_stats: dict[str, Any] = {}
    if len(position_df) > 0:
        base_rate = float(position_df["is_change_point"].mean())
        by_flag = {}
        for flag in ("is_newline", "is_reflection", "is_digit", "is_think_end"):
            sub = position_df[position_df[flag]]
            by_flag[flag] = {
                "n": int(len(sub)),
                "change_point_rate": float(sub["is_change_point"].mean()) if len(sub) else None,
            }
        near_boundary = position_df["dist_to_prompt_end"].abs() <= 32
        change_point_stats = {
            "overall_change_point_rate": base_rate,
            "n_positions": int(len(position_df)),
            "by_token_type": by_flag,
            "near_prompt_boundary": {
                "n": int(near_boundary.sum()),
                "change_point_rate": (
                    float(position_df.loc[near_boundary, "is_change_point"].mean())
                    if near_boundary.sum()
                    else None
                ),
            },
            "elsewhere": {
                "n": int((~near_boundary).sum()),
                "change_point_rate": (
                    float(position_df.loc[~near_boundary, "is_change_point"].mean())
                    if (~near_boundary).sum()
                    else None
                ),
            },
        }

    return {
        "n_traces": int(rdelta_df["trace_id"].nunique()),
        "n_rdelta_rows": int(len(rdelta_df)),
        "n_position_rows": int(len(position_df)),
        "num_layers_recorded": len(curves),
        "r_delta_curves_by_layer": curves,
        "reuse_horizon_delta_star": reuse_horizon,
        "change_points": change_point_stats,
    }


def run_temporal_stability_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
    """Resumable job driver, same shape as every other Phase 1 job."""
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

    num_layers = model.config.num_hidden_layers
    cfg = TemporalStabilityConfig(
        layers=config["layers"],
        deltas=tuple(config.get("deltas", DEFAULT_DELTAS)),
        anchor_stride=config.get("anchor_stride", 8),
        change_point_r1_threshold=config.get("change_point_r1_threshold", 0.7),
        budget=config["budget"],
        num_sink=config["num_sink"],
        num_local=config["num_local"],
    )

    with timer.stage("build_items"):
        items = _build_items(config)

    with timer.stage("generate_and_analyze"):
        for trace_id, dataset, prompt in items:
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
            rdelta_df, position_df = analyze_trace(model, tokenizer, trace, cfg)
            rdelta_df.to_parquet(raw_dir / f"{trace_id}_rdelta.parquet")
            position_df.to_parquet(raw_dir / f"{trace_id}_positions.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        rdelta_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_rdelta.parquet"))]
        pos_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_positions.parquet"))]
        rdelta_df = pd.concat(rdelta_all, ignore_index=True) if rdelta_all else pd.DataFrame()
        position_df = pd.concat(pos_all, ignore_index=True) if pos_all else pd.DataFrame()
        agg = aggregate_temporal_stability(rdelta_df, position_df, num_layers)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
