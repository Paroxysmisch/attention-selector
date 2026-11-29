"""Test 1.9 -- error compounding (§5.1.9): does a small per-step error
snowball over long generation?

Motivated directly by test 1.2b's headline finding: at B in
{1024, 2048, 4096}, test 1.2a's own single-step teacher-forced KL is
saturated near zero (~1e-7 nats), yet free-running pass@1 collapses
from 25.8% (dense) to 6.67% at every one of those budgets. This test
is where that gap gets investigated directly.

Three parts:
1. Single-step vs accumulated teacher-forced KL, on freshly generated
   traces (not reusing 1.2a's stored ones -- `generate_trace` has no
   fixed seed in that run, so its exact traces can't be reproduced;
   generating fresh ones and computing *both* KL variants on them in
   the same pass gives a cleaner, directly-comparable dataset than
   trying to match 1.2a's specific traces after the fact).
   - Single step: `sparse_query_positions={sampled positions}` --
     only the row we're reading the logits from is sparse; its own
     history (everything before it) is fully dense. Matches 1.2a's
     method exactly.
   - Accumulated: `sparse_query_positions=None` -- every row in the
     sequence is sparse, so the KV history that a later sampled
     position attends to was itself produced under sparsity at every
     earlier position. This is what "errors accumulate" means
     mechanically: layer l's sparse attention output at an early
     position differs from dense, that difference propagates through
     the residual stream into every later layer and position's
     computation (including what that position contributes as a key/
     value to even later positions) -- not just a lost-tail-of-
     distribution effect confined to one row.
2. Free-running correlation, using test 1.2b's saved completions:
   first-divergence position (approximated at the character level
   against the oracle-dense seed-0 completion, then mapped to a token
   count -- 1.2b's run_oracle_stage only persisted decoded text, not
   raw token ids, so an exact token-level diff isn't available after
   the fact) related to each sample's correctness and output length.
3. Decision points: label each sampled position by the dense model's
   own next-token entropy (top decile = "decision point") and by
   decoded-token reflection markers (reusing temporal_stability.py's
   `_token_flags`); test whether accumulated KL is higher at decision
   points via a permutation test (shuffle the decision-point labels
   across positions within each trace, not across traces, to respect
   each trace's own marginal entropy distribution).

The intervention (§5.1.9's exploratory budget-boost run) is scoped as
a separate, explicitly budgeted follow-up given its own ~1.5 GPU-hour
allowance -- not built in this module, see docs/PLAN_phase1.md /
reports/phase1/LOG.md for whether it was run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine
from sparsesel.analysis.phase1.oracle_sufficiency import kl_divergence_rows
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json
from sparsesel.analysis.phase1.temporal_stability import _token_flags

DEFAULT_BUDGETS = (1024, 2048)


def _decode_positions(trace: GeneratedTrace, decode_stride: int) -> list[int]:
    return list(range(trace.prompt_len, trace.total_len, decode_stride))


@dataclass
class CompoundingRow:
    trace_id: str
    dataset: str
    decode_position: int
    budget: int
    kl_single_step: float
    kl_accumulated: float
    dense_entropy: float
    is_decision_point: bool
    is_reflection: bool


def run_compounding_for_trace(
    model,
    tokenizer,
    trace: GeneratedTrace,
    decode_stride: int,
    budgets: tuple[int, ...],
    num_sink: int,
    num_local: int,
    entropy_decision_quantile: float = 0.9,
) -> pd.DataFrame:
    positions = _decode_positions(trace, decode_stride)
    if not positions:
        return pd.DataFrame()
    pos_tensor = torch.tensor(positions, dtype=torch.long)
    input_ids = trace.input_ids.to(model.device)

    with torch.no_grad():
        dense_out = model(input_ids, use_cache=False)
        dense_logits = dense_out.logits[0, pos_tensor, :].float().cpu()
    torch.cuda.empty_cache()

    dense_probs = torch.softmax(dense_logits, dim=-1)
    dense_entropy = (-(dense_probs * (dense_probs.clamp_min(1e-12)).log()).sum(dim=-1)).numpy()
    entropy_cutoff = float(np.quantile(dense_entropy, entropy_decision_quantile))
    is_decision = dense_entropy >= entropy_cutoff

    flags = _token_flags(tokenizer, trace.input_ids, positions)
    is_reflection = flags["is_reflection"].to_numpy()

    rows: list[CompoundingRow] = []
    for budget in budgets:
        single_cfg = OracleMaskConfig(
            rule="topk",
            budget=budget,
            granularity="per_kv_head",
            num_sink=num_sink,
            num_local=num_local,
            sparse_query_positions=frozenset(positions),
        )
        engine = OracleMaskEngine(single_cfg)
        engine.install(model)
        try:
            with torch.no_grad():
                single_logits = (
                    model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
                )
        finally:
            engine.uninstall(model)
        torch.cuda.empty_cache()
        kl_single = kl_divergence_rows(dense_logits, single_logits)

        accum_cfg = OracleMaskConfig(
            rule="topk",
            budget=budget,
            granularity="per_kv_head",
            num_sink=num_sink,
            num_local=num_local,
            sparse_query_positions=None,
        )
        engine = OracleMaskEngine(accum_cfg)
        engine.install(model)
        try:
            with torch.no_grad():
                accum_logits = (
                    model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
                )
        finally:
            engine.uninstall(model)
        torch.cuda.empty_cache()
        kl_accum = kl_divergence_rows(dense_logits, accum_logits)

        for i, pos in enumerate(positions):
            rows.append(
                CompoundingRow(
                    trace_id=trace.trace_id,
                    dataset=trace.dataset,
                    decode_position=pos - trace.prompt_len,
                    budget=budget,
                    kl_single_step=float(kl_single[i].item()),
                    kl_accumulated=float(kl_accum[i].item()),
                    dense_entropy=float(dense_entropy[i]),
                    is_decision_point=bool(is_decision[i]),
                    is_reflection=bool(is_reflection[i]),
                )
            )

    return pd.DataFrame([r.__dict__ for r in rows])


def permutation_test_decision_point_kl(
    df: pd.DataFrame, kl_col: str = "kl_accumulated", n_perm: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Within each trace, shuffle which positions are "decision points"
    (preserving each trace's own count/marginal) and recompute the
    decision-vs-other mean-KL gap; p-value is the fraction of permuted
    gaps at least as large as the observed one."""
    observed_gap = (
        df.loc[df["is_decision_point"], kl_col].mean()
        - df.loc[~df["is_decision_point"], kl_col].mean()
    )
    if pd.isna(observed_gap):
        return {"observed_gap": None, "p_value": None, "n_perm": n_perm}

    rng = np.random.default_rng(seed)
    perm_gaps = np.empty(n_perm)
    for p in range(n_perm):
        shuffled = df.groupby("trace_id")["is_decision_point"].transform(
            lambda s: rng.permutation(s.to_numpy())
        )
        dp = df[kl_col][shuffled.to_numpy()]
        other = df[kl_col][~shuffled.to_numpy()]
        perm_gaps[p] = dp.mean() - other.mean()

    p_value = float((perm_gaps >= observed_gap).mean())
    return {
        "observed_gap": float(observed_gap),
        "p_value": p_value,
        "n_perm": n_perm,
        "perm_gap_mean": float(perm_gaps.mean()),
        "perm_gap_std": float(perm_gaps.std()),
    }


_THINK_END_RE = re.compile(r"</think>")


def approximate_first_divergence_char(text_a: str, text_b: str) -> int | None:
    """Character offset of the first difference between two completion
    texts, or None if identical (over their shared length)."""
    n = min(len(text_a), len(text_b))
    for i in range(n):
        if text_a[i] != text_b[i]:
            return i
    return None if text_a[:n] == text_b[:n] else n


def relate_divergence_to_outcomes(
    dense_eq_df: pd.DataFrame, sparse_df: pd.DataFrame, tokenizer
) -> pd.DataFrame:
    """Per problem (sample_index 0 only, the seed shared across every
    stage -- see module docstring): first-divergence char offset
    between the oracle-dense and sparse completions, converted to an
    approximate token count, alongside correctness and length."""
    dense0 = dense_eq_df[dense_eq_df["sample_index"] == 0].set_index("problem_id")
    sparse0 = sparse_df[sparse_df["sample_index"] == 0].set_index("problem_id")
    common = sorted(set(dense0.index) & set(sparse0.index))

    rows = []
    for pid in common:
        d = dense0.loc[pid]
        s = sparse0.loc[pid]
        char_pos = approximate_first_divergence_char(d["completion_text"], s["completion_text"])
        tok_pos = None
        if char_pos is not None:
            tok_pos = len(
                tokenizer(d["completion_text"][:char_pos], add_special_tokens=False)["input_ids"]
            )
        rows.append(
            {
                "problem_id": pid,
                "first_divergence_token": tok_pos,
                "sparse_correct": bool(s["correct"]),
                "dense_correct": bool(d["correct"]),
                "sparse_output_len": int(s["output_len"]),
                "dense_output_len": int(d["output_len"]),
                "length_inflation": int(s["output_len"]) - int(d["output_len"]),
            }
        )
    return pd.DataFrame(rows)


def aggregate_error_compounding(
    compounding_df: pd.DataFrame, divergence_df: pd.DataFrame, permutation_results: dict[str, Any]
) -> dict[str, Any]:
    if len(compounding_df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    by_budget = (
        compounding_df.groupby("budget")[["kl_single_step", "kl_accumulated"]]
        .median()
        .reset_index()
    )
    by_budget["accumulation_ratio"] = by_budget["kl_accumulated"] / by_budget[
        "kl_single_step"
    ].clip(lower=1e-30)

    divergence_summary: dict[str, Any] = {}
    if len(divergence_df):
        valid = divergence_df.dropna(subset=["first_divergence_token"])
        divergence_summary = {
            "n_pairs": int(len(divergence_df)),
            "n_with_divergence": int(len(valid)),
            "median_first_divergence_token": (
                float(valid["first_divergence_token"].median()) if len(valid) else None
            ),
            "mean_length_inflation": float(divergence_df["length_inflation"].mean()),
            "sparse_pass_rate": float(divergence_df["sparse_correct"].mean()),
        }

    return {
        "n_traces": int(compounding_df["trace_id"].nunique()),
        "n_rows": int(len(compounding_df)),
        "by_budget": by_budget.to_dict(orient="records"),
        "divergence_vs_outcomes": divergence_summary,
        "decision_point_permutation_test": permutation_results,
    }


def run_error_compounding_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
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

    with timer.stage("build_items"):
        items = _build_items(config)

    budgets = tuple(config.get("budgets", DEFAULT_BUDGETS))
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
            df = run_compounding_for_trace(
                model,
                tokenizer,
                trace,
                decode_stride=config["decode_stride"],
                budgets=budgets,
                num_sink=config["num_sink"],
                num_local=config["num_local"],
            )
            df.to_parquet(raw_dir / f"{trace_id}.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        all_dfs = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))]
        compounding_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

        permutation_results: dict[str, Any] = {}
        if len(compounding_df):
            permutation_results = permutation_test_decision_point_kl(compounding_df)

        divergence_df = pd.DataFrame()
        free_running_dir = Path(config.get("free_running_dir", "data/phase1_runs/free_running"))
        dense_eq_path = free_running_dir / "dense_equivalence_scored.parquet"
        if dense_eq_path.exists():
            dense_eq_df = pd.read_parquet(dense_eq_path)
            for budget in budgets:
                sp_path = free_running_dir / f"budget_{budget}_scored.parquet"
                if sp_path.exists():
                    sparse_df = pd.read_parquet(sp_path)
                    d = relate_divergence_to_outcomes(dense_eq_df, sparse_df, tokenizer)
                    d["budget"] = budget
                    divergence_df = pd.concat([divergence_df, d], ignore_index=True)
            if len(divergence_df):
                divergence_df.to_parquet(run_dir / "divergence_vs_outcomes.parquet")

        agg = aggregate_error_compounding(compounding_df, divergence_df, permutation_results)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
