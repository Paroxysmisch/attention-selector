"""Test 1.1 -- concentration: how sparse is attention, and how variable?

Generates (or reuses) text, then runs the online analysis pass (§4.3)
over the full sequence to get per-(layer, head, position) statistics,
and aggregates them into the outputs §5.1.1 asks for: medians by layer/
head/position-bin/dataset, a within-head variability ratio, and a
dense-head table.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from sparsesel.analysis.phase1.online_pass import OnlinePass, OnlinePassConfig
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json

# Log-scale decode-position bins (§3 of the brief): [0,512), [512,1K), ...
POSITION_BIN_EDGES = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]
POSITION_BIN_LABELS = [
    f"[{POSITION_BIN_EDGES[i]},{POSITION_BIN_EDGES[i + 1]})"
    for i in range(len(POSITION_BIN_EDGES) - 1)
]


def position_bin(decode_position: pd.Series) -> Any:
    return pd.cut(
        decode_position,
        bins=POSITION_BIN_EDGES,
        labels=POSITION_BIN_LABELS,
        right=False,
        include_lowest=True,
    )


@dataclass
class GeneratedTrace:
    trace_id: str
    dataset: str
    prompt_len: int
    total_len: int
    input_ids: torch.Tensor  # (1, total_len) full sequence, prompt + generated


def generate_trace(
    model,
    tokenizer,
    prompt: str,
    trace_id: str,
    dataset: str,
    max_new_tokens: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    use_chat_template: bool = True,
) -> GeneratedTrace:
    """temperature/top_p/top_k default to the model card's recommended
    settings for Qwen3 thinking mode (brief §4.2). `use_chat_template`
    defaults to True: wraps `prompt` as a user turn via the tokenizer's
    chat template with `enable_thinking=True` (Qwen3's default --
    thinking is something the model generates itself as part of its
    own output, not pre-inserted by the template; passing
    `enable_thinking=False` would instead *force* an empty
    `<think>\\n\\n</think>` into the prompt). See docs/decisions.md for
    why this flag exists and defaults to True only as of test 1.7 --
    every earlier Phase 1 test (1.1, 1.2a, 1.3, 1.6, 1.8, 1.4) called
    this function before the chat-template gap was caught, so those
    traces are raw-text completions, not real chat/thinking turns."""
    if use_chat_template:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        # the rendered string already carries <|im_start|> etc.; adding
        # the tokenizer's own special tokens on top would double them up.
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            pad_token_id=tokenizer.eos_token_id,
        )
    return GeneratedTrace(
        trace_id=trace_id,
        dataset=dataset,
        prompt_len=prompt_len,
        total_len=out.shape[1],
        input_ids=out[0:1],
    )


def analyze_trace(
    model,
    trace: GeneratedTrace,
    decode_stride: int = 8,
    prompt_stride: int = 64,
    layers: set[int] | None = None,
) -> pd.DataFrame:
    """Run the online pass over one trace's full sequence, sampling query
    positions at `decode_stride` in the generated region and
    `prompt_stride` in the prompt (matching Phase 0's pilot convention,
    §0.1 of docs/PLAN_phase1.md), for all (or the given) layers."""
    decode_positions = list(range(trace.prompt_len, trace.total_len, decode_stride))
    prompt_positions = list(range(0, trace.prompt_len, prompt_stride))
    positions = torch.tensor(sorted(set(decode_positions + prompt_positions)), dtype=torch.long)

    cfg = OnlinePassConfig(prompt_len=trace.prompt_len, query_positions=positions, layers=layers)
    op = OnlinePass(cfg)
    op.install(model)
    try:
        with torch.no_grad():
            model(trace.input_ids.to(model.device))
    finally:
        op.uninstall(model)

    df = op.to_dataframe()
    df["trace_id"] = trace.trace_id
    df["dataset"] = trace.dataset
    df["total_len"] = trace.total_len
    df["prompt_len"] = trace.prompt_len
    return df


def aggregate_concentration(
    df: pd.DataFrame, num_sink: int = 128, num_local: int = 128
) -> dict[str, Any]:
    """§5.1.1 outputs: medians by layer/head, by position bin, by
    dataset, per-head variability ratio, and the dense-head table."""
    df = df.copy()
    df["decode_position"] = df["position"] - df["prompt_len"]
    clipped: pd.Series = df["decode_position"].clip(lower=0)  # type: ignore[assignment]
    df["bin"] = position_bin(clipped)

    by_layer_head = (
        df.groupby(["layer", "head"])
        .agg(
            median_k99_extra=("tokens_to_0.99_extra", "median"),
            median_k95_extra=("tokens_to_0.95_extra", "median"),
            median_k90_extra=("tokens_to_0.9_extra", "median"),
            n_rows=("position", "count"),
        )
        .reset_index()
    )

    by_bin = (
        df.groupby(["bin"], observed=False)
        .agg(
            median_k99_extra=("tokens_to_0.99_extra", "median"),
            q25_k99_extra=("tokens_to_0.99_extra", lambda s: s.quantile(0.25)),
            q75_k99_extra=("tokens_to_0.99_extra", lambda s: s.quantile(0.75)),
            n_traces=("trace_id", "nunique"),
            n_positions=("position", "count"),
        )
        .reset_index()
    )

    by_dataset = (
        df.groupby(["dataset"])
        .agg(
            median_k99_extra=("tokens_to_0.99_extra", "median"),
            median_entropy=("entropy", "median"),
            n_traces=("trace_id", "nunique"),
        )
        .reset_index()
    )

    # within-head variability: ratio of 90th to 10th percentile of k+_0.99
    # across steps (one ratio per (layer, head))
    def _variability(group: pd.DataFrame) -> float:
        p90 = group["tokens_to_0.99_extra"].quantile(0.90)
        p10 = group["tokens_to_0.99_extra"].quantile(0.10)
        if p10 <= 0:
            return float("inf") if p90 > 0 else float("nan")
        return float(p90 / p10)

    variability_series: pd.Series = df.groupby(["layer", "head"]).apply(  # type: ignore[assignment]
        _variability, include_groups=False
    )
    variability_series.name = "p90_p10_ratio"
    variability = variability_series.reset_index()

    # dense heads: median k+_0.99 / seq_len > 0.2 (approximated using total_len per row)
    df["k99_extra_frac"] = df["tokens_to_0.99_extra"] / df["total_len"].clip(lower=1)  # type: ignore[assignment]
    dense_heads_series: pd.Series = df.groupby(["layer", "head"])[  # type: ignore[assignment]
        "k99_extra_frac"
    ].median()
    dense_heads_series.name = "median_k99_extra_frac"
    dense_heads = dense_heads_series.reset_index()
    dense_heads["is_dense"] = dense_heads["median_k99_extra_frac"] > 0.2

    frac_variable = float((variability["p90_p10_ratio"].replace([np.inf], np.nan) > 4).mean())

    return {
        "n_traces": int(df["trace_id"].nunique()),
        "n_rows": int(len(df)),
        "by_layer_head": by_layer_head.to_dict(orient="records"),
        "by_position_bin": by_bin.to_dict(orient="records"),
        "by_dataset": by_dataset.to_dict(orient="records"),
        "variability": variability.to_dict(orient="records"),
        "frac_heads_with_ratio_gt_4": frac_variable,
        "dense_heads": dense_heads.to_dict(orient="records"),
    }


def _build_items(config: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Returns [(trace_id, dataset, prompt), ...] from the yaml config,
    reusing Phase 0's dataset loaders and generators."""
    from transformers import AutoTokenizer

    from sparsesel.data.loaders import load_aime, load_gpqa_diamond
    from sparsesel.data.multiturn import generate_multiturn_item, render_prompt
    from sparsesel.data.phase_switch import generate_phase_switch_item
    from sparsesel.data.ruler.generators import GENERATORS

    items: list[tuple[str, str, str]] = []
    ds = config["datasets"]

    if "aime" in ds:
        aime_cfg = ds["aime"]
        aime_items = load_aime(aime_cfg["hf_id"], aime_cfg["revision"])[: aime_cfg["num_items"]]
        for i, item in enumerate(aime_items):
            items.append((f"aime_{i}", "aime", item["prompt"]))

    if "gpqa" in ds:
        gpqa_cfg = ds["gpqa"]
        gpqa_items = load_gpqa_diamond(gpqa_cfg["hf_id"], gpqa_cfg["revision"])[
            : gpqa_cfg["num_items"]
        ]
        for i, item in enumerate(gpqa_items):
            items.append((f"gpqa_{i}", "gpqa", item["prompt"]))

    if "ruler" in ds:
        ruler_cfg = ds["ruler"]
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        task_names = list(GENERATORS.keys())
        for i in range(ruler_cfg["num_items"]):
            task_name = task_names[i % len(task_names)]
            gen_item = GENERATORS[task_name](tokenizer, ruler_cfg["target_tokens"], i)
            items.append((f"ruler_{task_name}_{i}", "ruler", gen_item.prompt))

    if "phase_switch" in ds:
        ps_cfg = ds["phase_switch"]
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        for i in range(ps_cfg["num_items"]):
            gen_item = generate_phase_switch_item(tokenizer, ps_cfg["target_tokens"], seed=i)
            items.append((f"phase_switch_{i}", "phase_switch", gen_item.prompt))

    if "multiturn" in ds:
        mt_cfg = ds["multiturn"]
        for i in range(mt_cfg["num_items"]):
            mt_item = generate_multiturn_item(mt_cfg["num_filler_turns"], seed=i)
            items.append((f"multiturn_{i}", "multiturn", render_prompt(mt_item)))

    return items


def run_concentration_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
    """Resumable job: generates each configured item (if not already
    done), runs the online pass over it, and writes the per-trace raw
    rows + a final aggregate. Safe to interrupt and rerun -- completed
    traces are skipped via `completed.json` in `run_dir`."""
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
            df = analyze_trace(
                model,
                trace,
                decode_stride=config["decode_stride"],
                prompt_stride=config["prompt_stride"],
                layers=None,
            )
            df.to_parquet(raw_dir / f"{trace_id}.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        all_dfs = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))]
        full = pd.concat(all_dfs, ignore_index=True)
        agg = aggregate_concentration(
            full, num_sink=config["num_sink"], num_local=config["num_local"]
        )
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
