"""Test 1.2a -- oracle sufficiency (budget sweep): how much next-token
information does a budget-B oracle-sparse forward lose relative to
dense, and does top-p at a fixed mass threshold match top-k's curve at
a lower average budget?

Reuses the oracle masking engine (§4.1, `oracle_mask.py`) in its
teacher-forced single-step mode: for a set of sampled decode positions,
one forward per (rule, budget) sparsifies only those positions'
attention at every layer simultaneously (the realistic "what if this
step ran sparse" setting) while every other row stays fully dense,
since sparsifying position i only ever changes position i's own
downstream computation (its residual stream, never another position's
keys/values -- see `oracle_mask.py`'s module docstring). A plain dense
forward gives the baseline logits to compare against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch import Tensor

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json

DEFAULT_BUDGETS = (128, 256, 512, 1024, 2048, 4096)
# Effectively unbounded: lets top-p's own 0.99-mass stopping rule (not a
# budget cap) determine how many keys get selected.
UNBOUNDED_BUDGET = 10**7


def kl_divergence_rows(dense_logits: Tensor, sparse_logits: Tensor) -> Tensor:
    """KL(P_dense || Q_sparse) per row, in nats. `logits` shape (n, vocab)."""
    dense_log_probs = torch.log_softmax(dense_logits.float(), dim=-1)
    sparse_log_probs = torch.log_softmax(sparse_logits.float(), dim=-1)
    dense_probs = dense_log_probs.exp()
    return (dense_probs * (dense_log_probs - sparse_log_probs)).sum(dim=-1)


@dataclass
class SufficiencyRow:
    trace_id: str
    dataset: str
    decode_position: int
    rule: str
    budget_requested: int
    mean_actual_set_size: float
    kl_nats: float


def _decode_log_positions(trace: GeneratedTrace, decode_stride: int) -> list[int]:
    return list(range(trace.prompt_len, trace.total_len, decode_stride))


def _mean_set_size_by_position(logs: list, positions: list[int]) -> dict[int, float]:
    """Mean `selected_set_size` across logged layers, per absolute position."""
    by_pos: dict[int, list[int]] = {p: [] for p in positions}
    for log in logs:
        if log.position in by_pos:
            by_pos[log.position].append(log.selected_set_size)
    return {p: (sum(v) / len(v) if v else float("nan")) for p, v in by_pos.items()}


def run_budget_sweep_for_trace(
    model,
    trace: GeneratedTrace,
    decode_stride: int,
    budgets: tuple[int, ...] = DEFAULT_BUDGETS,
    top_p: float = 0.99,
    num_sink: int = 128,
    num_local: int = 128,
) -> pd.DataFrame:
    positions = _decode_log_positions(trace, decode_stride)
    if not positions:
        return pd.DataFrame()
    pos_tensor = torch.tensor(positions, dtype=torch.long)
    input_ids = trace.input_ids.to(model.device)

    with torch.no_grad():
        dense_logits = model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
    torch.cuda.empty_cache()

    rows: list[SufficiencyRow] = []
    rule_configs: list[tuple[str, int, OracleMaskConfig]] = [
        (
            "topk",
            b,
            OracleMaskConfig(
                rule="topk",
                budget=b,
                granularity="per_kv_head",
                num_sink=num_sink,
                num_local=num_local,
                sparse_query_positions=frozenset(positions),
                log_positions=frozenset(positions),
            ),
        )
        for b in budgets
    ]
    rule_configs.append(
        (
            "topp_0.99",
            UNBOUNDED_BUDGET,
            OracleMaskConfig(
                rule="topp",
                top_p=top_p,
                budget=UNBOUNDED_BUDGET,
                granularity="per_kv_head",
                num_sink=num_sink,
                num_local=num_local,
                sparse_query_positions=frozenset(positions),
                log_positions=frozenset(positions),
            ),
        )
    )

    for rule_name, budget_requested, cfg in rule_configs:
        engine = OracleMaskEngine(cfg)
        engine.install(model)
        try:
            with torch.no_grad():
                sparse_logits = (
                    model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
                )
        finally:
            engine.uninstall(model)
        torch.cuda.empty_cache()

        kl = kl_divergence_rows(dense_logits, sparse_logits)
        mean_set_size = _mean_set_size_by_position(engine.logs, positions)
        for i, pos in enumerate(positions):
            rows.append(
                SufficiencyRow(
                    trace_id=trace.trace_id,
                    dataset=trace.dataset,
                    decode_position=pos - trace.prompt_len,
                    rule=rule_name,
                    budget_requested=budget_requested,
                    mean_actual_set_size=mean_set_size[pos],
                    kl_nats=float(kl[i].item()),
                )
            )

    return pd.DataFrame([r.__dict__ for r in rows])


def aggregate_oracle_sufficiency(df: pd.DataFrame) -> dict[str, Any]:
    """§5.1.2a outputs: does KL fall steeply between B=512 and B=2048,
    and does top-p@0.99 match top-k's KL at a lower average budget?"""
    if len(df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    topk = df[df["rule"] == "topk"]
    by_budget = (
        topk.groupby("budget_requested")
        .agg(
            median_kl_nats=("kl_nats", "median"),
            mean_actual_set_size=("mean_actual_set_size", "mean"),
            n_rows=("kl_nats", "count"),
        )
        .reset_index()
        .sort_values("budget_requested")
    )

    steep_drop: dict[str, Any] = {}
    row_512 = by_budget[by_budget["budget_requested"] == 512]
    row_2048 = by_budget[by_budget["budget_requested"] == 2048]
    if len(row_512) and len(row_2048):
        kl_512 = float(row_512["median_kl_nats"].iloc[0])  # type: ignore[attr-defined]
        kl_2048 = float(row_2048["median_kl_nats"].iloc[0])  # type: ignore[attr-defined]
        steep_drop = {
            "median_kl_at_512": kl_512,
            "median_kl_at_2048": kl_2048,
            "ratio_512_over_2048": (kl_512 / kl_2048) if kl_2048 > 0 else float("inf"),
        }

    topp = df[df["rule"] == "topp_0.99"]
    topp_summary: dict[str, Any] = {}
    matching_budget: dict[str, Any] = {}
    if len(topp):
        topp_median_kl = float(topp["kl_nats"].median())  # type: ignore[attr-defined]
        topp_mean_set_size = float(topp["mean_actual_set_size"].mean())
        topp_summary = {
            "median_kl_nats": topp_median_kl,
            "mean_actual_set_size": topp_mean_set_size,
        }
        # smallest top-k budget whose median KL is <= top-p's median KL
        candidates = by_budget[by_budget["median_kl_nats"] <= topp_median_kl]
        if len(candidates):
            matched = candidates.sort_values("budget_requested").iloc[0]  # type: ignore[call-overload]
            matching_budget = {
                "smallest_topk_budget_matching_topp_kl": float(matched["budget_requested"]),
                "topp_beats_topk_at_lower_avg_budget": bool(
                    topp_mean_set_size < matched["budget_requested"]
                ),
            }
        else:
            matching_budget = {
                "smallest_topk_budget_matching_topp_kl": None,
                "note": "no swept top-k budget reaches top-p's median KL",
            }

    return {
        "n_traces": int(df["trace_id"].nunique()),
        "n_rows": int(len(df)),
        "by_budget": by_budget.to_dict(orient="records"),
        "steep_drop_512_to_2048": steep_drop,
        "topp_0.99": topp_summary,
        "topp_vs_topk_matching_budget": matching_budget,
    }


def run_oracle_sufficiency_job(
    config_path: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Resumable job driver mirroring `concentration.py`'s."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(config_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    completed_path = run_dir / "completed.json"
    completed: dict[str, str] = (
        json.loads(completed_path.read_text()) if completed_path.exists() else {}
    )

    budgets = tuple(config.get("budgets", DEFAULT_BUDGETS))
    top_p = config.get("top_p", 0.99)

    timer = RunTimer()
    with timer.stage("load_model"):
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        model = AutoModelForCausalLM.from_pretrained(
            config["model_hf_id"], torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")  # type: ignore[assignment]
        model.eval()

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
            df = run_budget_sweep_for_trace(
                model,
                trace,
                decode_stride=config["decode_stride"],
                budgets=budgets,
                top_p=top_p,
                num_sink=config["num_sink"],
                num_local=config["num_local"],
            )
            df.to_parquet(raw_dir / f"{trace_id}.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        all_dfs = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))]
        full = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        agg = aggregate_oracle_sufficiency(full)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
