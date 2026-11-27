"""Resumable job driver for test 1.6 (drift anatomy), mirroring
`concentration.py`'s structure: generate (or reuse config-matched items),
run `DriftPass` over the full sequence, write per-trace raw tables plus
a final aggregate.

Uses the same dataset config shape as `concentration.yaml` so it can
point at the same items for cross-test comparability, but a run of its
own: the concentration job didn't persist token ids, so getting real
query trajectories for drift needs its own teacher-forced forward over
freshly generated text (regeneration is non-deterministic -- these are
independent draws, not a replay of 1.1's exact traces).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.drift_pass import DriftPass, DriftPassConfig
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json


def analyze_trace_for_drift(
    model,
    trace: GeneratedTrace,
    layers: set[int],
    window_size: int,
    pca_rank: int,
    sample_stride: int,
    budget_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = DriftPassConfig(
        layers=layers,
        prompt_len=trace.prompt_len,
        window_size=window_size,
        pca_rank=pca_rank,
        sample_stride=sample_stride,
        budget_fraction=budget_fraction,
    )
    dp = DriftPass(cfg)
    dp.install(model)
    try:
        with torch.no_grad():
            model(trace.input_ids.to(model.device))
    finally:
        dp.uninstall(model)

    shift_df, rank_df, sample_df = dp.to_dataframes()
    for df in (shift_df, rank_df, sample_df):
        if len(df) > 0:
            df["trace_id"] = trace.trace_id
            df["dataset"] = trace.dataset
    return shift_df, rank_df, sample_df


def aggregate_drift(
    shift_df: pd.DataFrame, rank_df: pd.DataFrame, sample_df: pd.DataFrame
) -> dict[str, Any]:
    """§5.1.6 outputs: does d_t grow with decode position (P1.6a), do the
    top-4 PCA components explain >=70% of the trajectory in most heads
    (P1.6b), and does the mean term carry a non-trivial (>=10%) share of
    across-key score variance late in decoding (P1.6c)."""
    out: dict[str, Any] = {"n_traces": 0, "n_shift_rows": 0, "n_rank_rows": 0, "n_sample_rows": 0}
    if len(shift_df) > 0:
        out["n_traces"] = int(shift_df["trace_id"].nunique())
        out["n_shift_rows"] = int(len(shift_df))
        corr = shift_df.groupby(["trace_id", "layer", "head"]).apply(
            lambda g: g["window_start_decode"].corr(g["normalized_shift"], method="spearman"),
            include_groups=False,
        )
        out["grows_with_position"] = {
            "metric": "spearman(window_start_decode, normalized_shift) per (trace,layer,head)",
            "mean_corr": float(corr.mean()),
            "frac_positive": float((corr > 0).mean()),
            "n_series": int(len(corr)),
        }
        out["mean_normalized_shift_by_layer"] = (
            shift_df.groupby("layer")["normalized_shift"].mean().to_dict()
        )

    if len(rank_df) > 0:
        out["n_rank_rows"] = int(len(rank_df))
        frac_top4_ge_70 = float((rank_df["variance_explained_top4"] >= 0.70).mean())
        out["top4_explains_ge_70pct"] = {
            "frac_heads": frac_top4_ge_70,
            "mean_variance_explained_top4": float(rank_df["variance_explained_top4"].mean()),
            "mean_participation_ratio": float(rank_df["participation_ratio"].mean()),
        }

    if len(sample_df) > 0:
        out["n_sample_rows"] = int(len(sample_df))
        late_cutoff = float(sample_df["position_decode"].quantile(0.75))
        late = sample_df[sample_df["position_decode"] >= late_cutoff]
        out["mean_term_score_variance_share"] = {
            "late_decode_cutoff": late_cutoff,
            "mean_share_overall": float(sample_df["score_variance_share"].mean()),
            "mean_share_late": float(late["score_variance_share"].mean()) if len(late) else None,
            "frac_late_ge_0.10": float((late["score_variance_share"] >= 0.10).mean())
            if len(late)
            else None,
        }
        out["mean_topk_overlap_mean_sub"] = float(sample_df["topk_overlap_mean_sub"].mean())

    return out


def run_drift_job(
    config_path: Path,
    run_dir: Path,
    layers: set[int],
    window_size: int = 64,
    pca_rank: int = 8,
    sample_stride: int = 256,
    budget_fraction: float = 0.02,
) -> dict[str, Any]:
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
            shift_df, rank_df, sample_df = analyze_trace_for_drift(
                model,
                trace,
                layers=layers,
                window_size=window_size,
                pca_rank=pca_rank,
                sample_stride=sample_stride,
                budget_fraction=budget_fraction,
            )
            shift_df.to_parquet(raw_dir / f"{trace_id}_shift.parquet")
            rank_df.to_parquet(raw_dir / f"{trace_id}_rank.parquet")
            sample_df.to_parquet(raw_dir / f"{trace_id}_sample.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        shift_df = pd.concat(
            [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_shift.parquet"))],
            ignore_index=True,
        )
        rank_df = pd.concat(
            [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_rank.parquet"))],
            ignore_index=True,
        )
        sample_df = pd.concat(
            [pd.read_parquet(p) for p in sorted(raw_dir.glob("*_sample.parquet"))],
            ignore_index=True,
        )
        agg = aggregate_drift(shift_df, rank_df, sample_df)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    full_config = {
        **config,
        "drift_layers": sorted(layers),
        "window_size": window_size,
        "pca_rank": pca_rank,
        "sample_stride": sample_stride,
        "budget_fraction": budget_fraction,
    }
    write_run_json(run_dir, full_config, timer)
    return agg
