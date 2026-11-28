"""Test 1.5 -- cross-layer and cross-head overlap (§5.1.5): can one
selection serve many layers?

At sampled decode positions, for every layer ℓ:
  - a per-KV-head top-k set (same ranking convention as `oracle_mask.py`'s
    `per_kv_head` granularity): the realistic, byte-counted selection.
  - a layer-level selection: the union of those per-KV-head sets
    ("LessIsMore-style" per the brief), at the same total budget.

Two questions, both from the real model (no synthetic stand-in):
  1. Cross-layer: apply layer ℓ's layer-level union set to layer ℓ′'s
     own attention distribution and measure plain mass recall (not
     normalized against a "best achievable" set -- unlike test 1.4's
     R(Δ), the brief asks for recall here, nothing fancier), giving an
     R[ℓ, ℓ′] matrix.
  2. Within-layer: how well does a KV group's shared per-KV-head set
     cover each of the individual query heads in that group, and how
     well does the whole layer's union set cover each individual
     query head?

Memory shape: only the *grouped* (per-KV-head, summed over the query
heads in each group) distribution is kept across layers for the
cross-layer step -- cheap enough (num_kv_heads x n_positions x kv_len,
a few MB per layer) to hold for all 36 layers of a trace at once,
unlike test 1.4 which needed every single decode position and so
could only afford a layer subset. The much larger per-query-head
distribution is only ever transient, inside one layer's attention
call, used immediately for the within-layer coverage stats and then
discarded.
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
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json
from sparsesel.capture.oracle_stats import causal_attention_weights

ATTN_FN_NAME = "sparsesel_cross_layer_overlap"


@dataclass
class CrossLayerConfig:
    budget: int = 1024
    num_sink: int = 128
    num_local: int = 128
    decode_stride: int = 256
    query_chunk_size: int = 64
    prompt_len: int = 0


def _fixed_and_candidate(
    w: Tensor, pos: Tensor, num_sink: int, num_local: int
) -> tuple[Tensor, Tensor, Tensor]:
    """w: (..., n, kv_len). Returns (candidate_probs with sink/local/non-causal
    zeroed, the boolean fixed (sink|local) mask, fixed_count per row),
    broadcasting over any leading dims."""
    kv_len = w.shape[-1]
    device = w.device
    key_idx = torch.arange(kv_len, device=device).view(1, -1)
    posv = pos.view(-1, 1)
    sink_mask = key_idx < num_sink
    local_mask = (key_idx <= posv) & (key_idx > posv - num_local)
    causal_visible = key_idx <= posv
    fixed_mask = (sink_mask | local_mask) & causal_visible  # (n, kv_len)
    candidate = w.masked_fill(fixed_mask, 0.0).masked_fill(~causal_visible, 0.0)
    return candidate, fixed_mask, fixed_mask.sum(dim=-1)


def _topk_mask(candidate: Tensor, k_per_row: Tensor) -> Tensor:
    max_k = int(k_per_row.max().item()) if k_per_row.numel() else 0
    max_k = min(max_k, candidate.shape[-1])
    allowed = torch.zeros_like(candidate, dtype=torch.bool)
    if max_k <= 0:
        return allowed
    vals, idx = torch.topk(candidate, k=max_k, dim=-1)
    rank = torch.arange(max_k, device=candidate.device).view(*([1] * (candidate.dim() - 1)), -1)
    keep = (rank < k_per_row.unsqueeze(-1)) & (vals > 0)
    allowed.scatter_(-1, idx, keep)
    return allowed


def _full_selection_mask(candidate: Tensor, fixed_mask: Tensor, k_per_row: Tensor) -> Tensor:
    """The realistic, deployable selection: sink+local (always included,
    matching oracle_mask.py's actual masking engine and the §4.1
    convention that the budget *includes* sink+local) OR'd with the
    top-`k_per_row` extra candidates. Both of this test's metrics --
    cross-layer mass recall and within-layer per-head coverage -- are
    measured as an absolute fraction of a *normalized* distribution's
    total mass, not a ratio of two same-construction quantities, so
    omitting the always-included fixed region would understate both.
    (Test 1.4's R(Δ) is different: it's explicitly scoped to "excluding
    sink and local" per the brief's own definition, and is a ratio of
    two quantities that both exclude it, so leaving it out there is
    correct, not a bug -- see temporal_stability.py.)"""
    return _topk_mask(candidate, k_per_row) | fixed_mask


@dataclass
class CrossLayerCapture:
    config: CrossLayerConfig
    layer_grouped: dict[int, tuple[Tensor, Tensor]] = field(
        default_factory=dict
    )  # layer -> (pos, (kv_heads, n, kv_len))
    within_head_rows: list[dict[str, Any]] = field(default_factory=list)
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
        self._record(layer_idx, query, key)
        return out, None

    def _record(self, layer_idx: int, query: Tensor, key: Tensor) -> None:
        cfg = self.config
        seq_len = query.shape[2]
        kv_len = key.shape[2]
        offset = kv_len - seq_len
        abs_positions_all = torch.arange(offset, offset + seq_len, device=query.device)
        decode_mask = (abs_positions_all >= cfg.prompt_len) & (
            (abs_positions_all - cfg.prompt_len) % cfg.decode_stride == 0
        )
        sel_idx = torch.where(decode_mask)[0]
        if sel_idx.numel() == 0:
            return
        pos_sel = abs_positions_all[sel_idx]

        num_q_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        num_kv_groups = max(1, num_q_heads // num_kv_heads)
        n = sel_idx.numel()

        grouped_buf = torch.zeros(num_kv_heads, n, kv_len, dtype=torch.float32)
        chunk = cfg.query_chunk_size
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            q_chunk = query[:, :, sel_idx[start:end], :]
            pos_chunk = pos_sel[start:end]
            w = causal_attention_weights(q_chunk, key, pos_chunk)  # (1, num_q_heads, c, kv_len)
            per_q = w[0]  # (num_q_heads, c, kv_len)
            grouped = per_q.view(num_kv_heads, num_kv_groups, end - start, kv_len).sum(dim=1)
            grouped_buf[:, start:end, :] = grouped.detach().cpu()

            self._within_layer_coverage(layer_idx, per_q, grouped, pos_chunk, num_kv_groups)

        self.layer_grouped[layer_idx] = (pos_sel.cpu(), grouped_buf)

    def _within_layer_coverage(
        self, layer_idx: int, per_q: Tensor, grouped: Tensor, pos_chunk: Tensor, num_kv_groups: int
    ) -> None:
        cfg = self.config
        num_kv_heads, c, kv_len = grouped.shape
        candidate_grp, fixed_mask_grp, fixed_grp = _fixed_and_candidate(
            grouped, pos_chunk, cfg.num_sink, cfg.num_local
        )
        extra_budget = (cfg.budget - fixed_grp).clamp(min=0)  # (num_kv_heads, c)
        s_kv = _full_selection_mask(
            candidate_grp, fixed_mask_grp, extra_budget
        )  # (num_kv_heads, c, kv_len)
        s_union = s_kv.any(dim=0)  # (c, kv_len) -- union across kv heads, per position

        num_q_heads = per_q.shape[0]
        for q in range(num_q_heads):
            kv_group = q // num_kv_groups
            kv_group_coverage = (per_q[q] * s_kv[kv_group].float()).sum(dim=-1)  # (c,)
            union_coverage = (per_q[q] * s_union.float()).sum(dim=-1)  # (c,)
            for ci, pos in enumerate(pos_chunk.tolist()):
                self.within_head_rows.append(
                    {
                        "layer": layer_idx,
                        "query_head": q,
                        "position": pos,
                        "kv_group_coverage": float(kv_group_coverage[ci].item()),
                        "union_coverage": float(union_coverage[ci].item()),
                    }
                )

    def install(self, model) -> None:
        name = f"{ATTN_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]


def compute_cross_layer_recall(
    layer_grouped: dict[int, tuple[Tensor, Tensor]], cfg: CrossLayerConfig
) -> pd.DataFrame:
    """Builds each layer's union selection, then measures plain mass
    recall of that selection applied to every other layer's own
    distribution, at every shared sampled position."""
    layers = sorted(layer_grouped.keys())
    unions: dict[int, Tensor] = {}
    pos_by_layer: dict[int, Tensor] = {}
    for layer_idx in layers:
        pos, buf = layer_grouped[layer_idx]
        candidate, fixed_mask, fixed = _fixed_and_candidate(buf, pos, cfg.num_sink, cfg.num_local)
        extra_budget = (cfg.budget - fixed).clamp(min=0)
        s_kv = _full_selection_mask(candidate, fixed_mask, extra_budget)  # (kv_heads, n, kv_len)
        unions[layer_idx] = s_kv.any(dim=0)  # (n, kv_len)
        pos_by_layer[layer_idx] = pos

    rows: list[dict[str, Any]] = []
    for ly in layers:
        union_l = unions[ly]  # (n, kv_len)
        pos_l = pos_by_layer[ly]
        for lp in layers:
            pos_lp, buf_lp = layer_grouped[lp]
            if not torch.equal(pos_l, pos_lp):
                continue  # different position sets never happens here, but be safe
            # recall per kv head, averaged over kv heads. buf_lp is
            # *grouped* (summed over the num_kv_groups query heads
            # sharing this kv head), so each row sums to ~num_kv_groups,
            # not 1 -- normalize by the row's own total so "recall" is
            # a true fraction of that layer's own attention mass,
            # bounded in [0, 1], not an unnormalized multiple of it.
            row_total = buf_lp.sum(dim=-1).clamp(min=1e-9)  # (kv_heads, n)
            recall_per_head = (buf_lp * union_l.unsqueeze(0).float()).sum(dim=-1) / row_total
            recall = recall_per_head.mean(dim=0)  # (n,)
            for pi, pos in enumerate(pos_l.tolist()):
                rows.append(
                    {
                        "layer_l": ly,
                        "layer_lp": lp,
                        "position": pos,
                        "recall": float(recall[pi].item()),
                    }
                )
    return pd.DataFrame(rows)


def analyze_trace(
    model, trace: GeneratedTrace, cfg: CrossLayerConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = CrossLayerConfig(**{**cfg.__dict__, "prompt_len": trace.prompt_len})
    capture = CrossLayerCapture(cfg)
    capture.install(model)
    try:
        with torch.no_grad():
            model(trace.input_ids.to(model.device))
    finally:
        capture.uninstall(model)

    cross_df = compute_cross_layer_recall(capture.layer_grouped, cfg)
    within_df = pd.DataFrame(capture.within_head_rows)
    for df in (cross_df, within_df):
        if len(df):
            df["trace_id"] = trace.trace_id
            df["dataset"] = trace.dataset
    return cross_df, within_df


def aggregate_cross_layer_overlap(
    cross_df: pd.DataFrame, within_df: pd.DataFrame, num_layers: int
) -> dict[str, Any]:
    if len(cross_df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    matrix = cross_df.groupby(["layer_l", "layer_lp"])["recall"].median().reset_index()
    matrix_records = matrix.to_dict(orient="records")
    heatmap = [
        {
            "layer_l": int(rec["layer_l"]),  # type: ignore[call-overload]
            "layer_lp": int(rec["layer_lp"]),  # type: ignore[call-overload]
            "median_recall": float(rec["recall"]),  # type: ignore[call-overload]
        }
        for rec in matrix_records
    ]
    recall_lookup = {(h["layer_l"], h["layer_lp"]): h["median_recall"] for h in heatmap}
    layers = sorted({ly for ly, _ in recall_lookup})

    # contiguous mutual-recall block radius per layer: largest r such that
    # every layer in [l-r, l+r] has recall[l, l'] >= 0.9 AND recall[l', l] >= 0.9.
    block_radius: dict[str, int] = {}
    for ly in layers:
        r = 0
        while True:
            nxt = r + 1
            lo, hi = ly - nxt, ly + nxt
            ok = True
            for x in (lo, hi):
                if x not in layers:
                    continue
                if recall_lookup.get((ly, x), 0.0) < 0.9 or recall_lookup.get((x, ly), 0.0) < 0.9:
                    ok = False
                    break
            if not ok or (lo not in layers and hi not in layers):
                break
            r = nxt
        block_radius[str(ly)] = r

    within_summary: dict[str, Any] = {}
    if len(within_df) > 0:
        by_layer = (
            within_df.groupby("layer")
            .agg(
                median_kv_group_coverage=("kv_group_coverage", "median"),
                median_union_coverage=("union_coverage", "median"),
            )
            .reset_index()
        )
        within_summary = {
            "by_layer": by_layer.to_dict(orient="records"),
            "overall_median_kv_group_coverage": float(within_df["kv_group_coverage"].median()),
            "overall_median_union_coverage": float(within_df["union_coverage"].median()),
        }

    first_two = [0, 1]
    last_n = max(1, num_layers // 6)
    last_layers = list(range(num_layers - last_n, num_layers))

    def _mean_recall_to_others(idxs: list[int]) -> float | None:
        vals = [
            recall_lookup[(ly, lp)]
            for ly in idxs
            for lp in layers
            if lp != ly and (ly, lp) in recall_lookup
        ]
        return float(sum(vals) / len(vals)) if vals else None

    return {
        "n_traces": int(cross_df["trace_id"].nunique()),
        "n_cross_rows": int(len(cross_df)),
        "n_within_rows": int(len(within_df)),
        "num_layers": num_layers,
        "recall_heatmap": heatmap,
        "mutual_recall_block_radius": block_radius,
        "within_layer_coverage": within_summary,
        "mean_recall_to_other_layers": {
            "first_two_layers": _mean_recall_to_others(first_two),
            "last_sixth_layers": _mean_recall_to_others(last_layers),
        },
    }


def run_cross_layer_overlap_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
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
    cfg = CrossLayerConfig(
        budget=config["budget"],
        num_sink=config["num_sink"],
        num_local=config["num_local"],
        decode_stride=config["decode_stride"],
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
            cross_df, within_df = analyze_trace(model, trace, cfg)
            cross_df.to_parquet(raw_dir / f"{trace_id}_cross.parquet")
            within_df.to_parquet(raw_dir / f"{trace_id}_within.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        cross_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_cross.parquet"))]
        within_all = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_within.parquet"))]
        cross_df = pd.concat(cross_all, ignore_index=True) if cross_all else pd.DataFrame()
        within_df = pd.concat(within_all, ignore_index=True) if within_all else pd.DataFrame()
        agg = aggregate_cross_layer_overlap(cross_df, within_df, num_layers)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
