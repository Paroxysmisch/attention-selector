"""Test 1.2b -- free-running confirmation (§5.1.2b): does the oracle
top-k budget picked by test 1.2a's teacher-forced sweep actually hold
up under real, free-running generation?

Pipeline (see docs/decisions.md for the engine-speed/throughput
decisions this follows):
  0. Dense reference: run separately via
     `scripts/vllm_dense_reference.py` (isolated vLLM venv) --
     `build_free_running_items` + `prepare_vllm_items_file` here
     prepare its input; `load_vllm_completions` reads its output back.
  1. Oracle engine-equivalence check: B=∞ (dense) through the HF
     oracle engine, same items/seeds, compared against the vLLM
     reference's accuracy and length distribution.
  2. Staged sparse bisection: B=2048, B=1024, one bisection step,
     phase-switch set, GPQA if time -- each run through
     `run_oracle_stage`, batched (batch=16, no continuous refill, see
     docs/decisions.md), 3 samples/problem (the measured-throughput
     tier), checkpointed incrementally, a wall-clock budget enforced
     by `run_free_running_job`'s scheduler rather than trusting any
     single stage to self-limit.

Accuracy: `scoring.py`'s AIME/GPQA extractors. Non-inferiority:
a paired cluster bootstrap over *problems* (not samples -- resampling
samples within a problem would understate variance, since a
problem's own difficulty is the dominant source of correlation across
its repeated samples), matching §3's "cluster bootstrap over traces"
requirement applied to this test's actual unit of exchangeability.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from sparsesel.analysis.phase1.oracle_decode import batched_oracle_generate, decode_sample
from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig
from sparsesel.analysis.phase1.scoring import score_completion


def build_free_running_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    from sparsesel.data.loaders import load_aime, load_gpqa_diamond

    items: list[dict[str, Any]] = []
    ds = config["datasets"]
    if "aime" in ds:
        cfg = ds["aime"]
        for i, it in enumerate(load_aime(cfg["hf_id"], cfg["revision"])[: cfg["num_items"]]):
            items.append(
                {
                    "problem_id": f"aime_{i}",
                    "dataset": "aime",
                    "prompt": it["prompt"],
                    "answer": it["answer"],
                }
            )
    if "gpqa" in ds:
        cfg = ds["gpqa"]
        for i, it in enumerate(
            load_gpqa_diamond(cfg["hf_id"], cfg["revision"])[: cfg["num_items"]]
        ):
            items.append(
                {
                    "problem_id": f"gpqa_{i}",
                    "dataset": "gpqa",
                    "prompt": it["prompt"],
                    "answer": it["answer"],
                }
            )
    return items


def prepare_vllm_items_file(items: list[dict[str, Any]], out_path: Path) -> None:
    out_path.write_text(json.dumps(items, indent=2))


def load_vllm_completions(out_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(out_dir.glob("*.json")):
        if p.name == "completed.json":
            continue
        rows.append(json.loads(p.read_text()))
    return pd.DataFrame(rows)


def score_dataframe(df: pd.DataFrame, text_col: str = "completion_text") -> pd.DataFrame:
    """A completion that never naturally stopped (hit the token cap
    mid-derivation) is scored incorrect outright, regardless of what
    `score_completion`'s fallback extraction finds -- that fallback
    (last standalone integer) exists for a completed-but-unboxed
    answer, not for picking a coincidental number out of an unfinished
    derivation. Measured why this matters directly: at an earlier,
    too-small max_new_tokens, 0/240 dense completions had a boxed
    answer and every one was truncated, yet the naive fallback still
    "scored" 8/240 correct by coincidence (see docs/decisions.md)."""
    df = df.copy()
    df["correct"] = [
        score_completion(t, a, d)
        for t, a, d in zip(df[text_col], df["answer"], df["dataset"], strict=True)
    ]
    if "finish_reason" in df.columns:
        df["correct"] &= df["finish_reason"] == "stop"
    if "hit_eos" in df.columns:
        df["correct"] &= df["hit_eos"]
    return df


def run_oracle_stage(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    num_samples: int,
    oracle_config: OracleMaskConfig | None,
    run_dir: Path,
    stage_name: str,
    max_new_tokens: int,
    batch_size: int = 16,
    deadline: float | None = None,
) -> pd.DataFrame:
    """Resumable: completed (problem_id, sample_index) pairs are
    skipped on rerun. Batches of up to `batch_size` waves across
    (item, sample_index) pairs -- no continuous refill (see module
    docstring and docs/decisions.md). `deadline` (a time.monotonic()
    value) stops starting new waves once passed, returning whatever
    completed so far; the caller decides what that means for the
    overall schedule."""
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / stage_name
    raw_dir.mkdir(exist_ok=True)
    completed_path = raw_dir / "completed.json"
    completed: set[str] = (
        set(json.loads(completed_path.read_text())) if completed_path.exists() else set()
    )

    # Grouped by sample_index first (not interleaved per item) so a
    # wave practically never mixes sample indices as long as
    # batch_size <= len(items) -- avoids relying on the mixed-wave
    # fallback below for any configuration this project actually uses.
    pending: list[tuple[dict[str, Any], int]] = [
        (item, s)
        for s in range(num_samples)
        for item in items
        if f"{item['problem_id']}::{s}" not in completed
    ]

    for start in range(0, len(pending), batch_size):
        if deadline is not None and time.monotonic() > deadline:
            break
        wave = pending[start : start + batch_size]
        sample_indices = {s for _, s in wave}
        if len(sample_indices) == 1:
            sample_index = next(iter(sample_indices))
            prompts = [it["prompt"] for it, _ in wave]
            problem_ids = [it["problem_id"] for it, _ in wave]
            samples = batched_oracle_generate(
                model, tokenizer, prompts, problem_ids, sample_index, max_new_tokens, oracle_config
            )
            ordered_wave = wave
        else:
            # Mixed sample_index wave (only possible if batch_size >
            # len(items)): one generate() call per distinct
            # sample_index. `samples` and `ordered_wave` are built in
            # the *same* grouped order here -- zipping the result
            # against the original (interleaved) `wave` instead would
            # silently pair each sample with the wrong item (caught via
            # a real run: every row in a mixed wave came out attributed
            # to the wrong problem's prompt/answer, since item and
            # sample advance through different orderings).
            samples = []
            ordered_wave = []
            for s in sample_indices:
                sub = [(it, idx) for it, idx in wave if idx == s]
                sub_samples = batched_oracle_generate(
                    model,
                    tokenizer,
                    [it["prompt"] for it, _ in sub],
                    [it["problem_id"] for it, _ in sub],
                    s,
                    max_new_tokens,
                    oracle_config,
                )
                samples.extend(sub_samples)
                ordered_wave.extend(sub)

        rows = []
        for (item, _), sample in zip(ordered_wave, samples, strict=True):
            text = decode_sample(tokenizer, sample)
            rows.append(
                {
                    "problem_id": item["problem_id"],
                    "dataset": item["dataset"],
                    "answer": item["answer"],
                    "sample_index": sample.sample_index,
                    "completion_text": text,
                    "output_len": len(sample.output_ids),
                    "hit_eos": sample.hit_eos,
                }
            )
        wave_df = pd.DataFrame(rows)
        wave_df.to_parquet(raw_dir / f"wave_{start}.parquet")
        for item, s in wave:
            completed.add(f"{item['problem_id']}::{s}")
        completed_path.write_text(json.dumps(sorted(completed)))
        print(f"  [{stage_name}] wave {start}: {len(wave)} samples done", flush=True)

    all_parts = [pd.read_parquet(p) for p in sorted(raw_dir.glob("wave_*.parquet"))]
    return pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()


@dataclass
class NonInferiorityResult:
    sparse_pass_rate: float
    dense_pass_rate: float
    diff: float
    diff_ci95: tuple[float, float]
    margin: float
    non_inferior: bool
    n_problems: int


def paired_bootstrap_noninferiority(
    sparse_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    margin: float = -0.05,
    n_boot: int = 1000,
    seed: int = 0,
) -> NonInferiorityResult:
    """Cluster bootstrap over *problems*: each resample draws whole
    problems (with all their samples) with replacement, not individual
    samples -- a problem's own difficulty correlates its repeated
    samples, so resampling samples directly would understate variance
    (§3's cluster-bootstrap requirement, applied to this test's unit
    of exchangeability)."""
    sparse_by_problem = sparse_df.groupby("problem_id")["correct"].mean()
    dense_by_problem = dense_df.groupby("problem_id")["correct"].mean()
    common = sorted(set(sparse_by_problem.index) & set(dense_by_problem.index))
    sparse_vals = sparse_by_problem.loc[common].to_numpy()
    dense_vals = dense_by_problem.loc[common].to_numpy()

    observed_diff = float(sparse_vals.mean() - dense_vals.mean())

    rng = np.random.default_rng(seed)
    n = len(common)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = sparse_vals[idx].mean() - dense_vals[idx].mean()
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    return NonInferiorityResult(
        sparse_pass_rate=float(sparse_vals.mean()),
        dense_pass_rate=float(dense_vals.mean()),
        diff=observed_diff,
        diff_ci95=(lo, hi),
        margin=margin,
        non_inferior=lo > margin,
        n_problems=n,
    )


def run_free_running_job(
    config_path: Path, run_dir: Path, hard_cap_hours: float = 12.0
) -> dict[str, Any]:
    """Staged scheduler: dense vLLM reference is run separately
    (see module docstring); this drives the HF-oracle-engine stages
    only, checking a wall-clock deadline before starting each new
    stage (not mid-stage -- `run_oracle_stage`'s own `deadline` stops
    starting new *waves* within a stage, so a stage can still end
    early too)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(config_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()
    deadline = start_time + hard_cap_hours * 3600

    items = build_free_running_items(config)
    aime_items = [it for it in items if it["dataset"] == "aime"]

    tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model_hf_id"], torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")  # type: ignore[assignment]
    model.eval()

    num_samples = config["num_samples_per_problem"]
    max_new_tokens = config["max_new_tokens"]
    batch_size = config.get("batch_size", 16)
    budgets = config["budgets"]  # e.g. [2048, 1024]

    stage_results: dict[str, Any] = {}
    stages_run: list[str] = []

    if config.get("run_dense_equivalence", True) and time.monotonic() <= deadline:
        # §4.1/§5.1.2b's engine-equivalence check: B=∞ through the HF
        # oracle engine itself (not vLLM -- a different sampling
        # implementation that won't match token-for-token regardless of
        # seed, see docs/decisions.md), seed index 0 only, so it pairs
        # token-for-token with every sparse budget's own seed-0 run for
        # test 1.9's first-divergence statistics.
        df = run_oracle_stage(
            model,
            tokenizer,
            aime_items,
            num_samples=1,
            oracle_config=None,
            run_dir=run_dir,
            stage_name="dense_equivalence",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            deadline=deadline,
        )
        scored = score_dataframe(df) if len(df) else df
        if len(scored):
            scored.to_parquet(run_dir / "dense_equivalence_scored.parquet")
        stage_results["dense_equivalence_pass_rate"] = (
            float(scored["correct"].mean()) if len(scored) else None
        )
        stages_run.append("dense_equivalence")

    for budget in budgets:
        if time.monotonic() > deadline:
            stage_results["hard_cap_hit_before"] = f"budget_{budget}"
            break
        cfg = OracleMaskConfig(
            rule="topk",
            budget=budget,
            granularity="per_kv_head",
            num_sink=config["num_sink"],
            num_local=config["num_local"],
        )
        df = run_oracle_stage(
            model,
            tokenizer,
            aime_items,
            num_samples,
            cfg,
            run_dir,
            stage_name=f"budget_{budget}",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            deadline=deadline,
        )
        scored = score_dataframe(df) if len(df) else df
        if len(scored):
            scored.to_parquet(run_dir / f"budget_{budget}_scored.parquet")
        stage_results[f"budget_{budget}_pass_rate"] = (
            float(scored["correct"].mean()) if len(scored) else None
        )
        stages_run.append(f"budget_{budget}")

    (run_dir / "schedule_summary.json").write_text(
        json.dumps(
            {
                "stages_run": stages_run,
                "elapsed_hours": (time.monotonic() - start_time) / 3600,
                "results": stage_results,
            },
            indent=2,
            default=str,
        )
    )
    return stage_results
