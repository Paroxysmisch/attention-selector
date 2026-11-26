"""Pilot trace generation + capture (§4.4): Qwen3-1.7B on a handful of
AIME, GPQA, RULER, and phase-switch items, end to end through generation,
teacher-forced capture, and the trace bank. Run before any full-scale job.

Scaled down from the full spec for tractability within one session (see
docs/decisions.md): short `max_new_tokens` and short RULER/phase-switch
target-token counts, not the full 32768-token / 32-64K-context settings
the full run would use.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import torch
from math_verify import parse, verify

from sparsesel.capture.attention_capture import AttentionCapture
from sparsesel.capture.oracle_stats import (
    causal_attention_weights,
    entropy,
    local_window_mass,
    log_sum_exp_denominator,
    prompt_vs_generated_mass,
    sink_mass,
    tokens_to_mass,
)
from sparsesel.data.loaders import load_aime, load_gpqa_diamond
from sparsesel.data.phase_switch import generate_phase_switch_item
from sparsesel.data.ruler.generators import GENERATORS, score_ruler_item
from sparsesel.models.loader import load_model_and_tokenizer
from sparsesel.store.tracebank import TraceRecord, append_to_manifest, write_trace

MASS_THRESHOLDS = [0.5, 0.9, 0.95, 0.99]
LOCAL_WINDOWS = [128, 512, 1024]
NUM_SINK = 128


def _sample_positions(prompt_len: int, total_len: int, decode_stride: int = 8) -> torch.Tensor:
    """Every 8th decode position + every 64th prompt position (§4.5),
    deduplicated and sorted."""
    decode_positions = list(range(prompt_len, total_len, decode_stride))
    prompt_positions = list(range(0, prompt_len, 64))
    positions = sorted(set(decode_positions + prompt_positions))
    return torch.tensor(positions, dtype=torch.long)


def _grade_aime(generated_text: str, gold_answer: str) -> bool:
    try:
        gold = parse(gold_answer)
        pred = parse(generated_text)
        return bool(verify(gold, pred))
    except Exception:  # noqa: BLE001 -- grading failures should not crash the pilot
        return False


def _grade_mc(generated_text: str, gold_letter: str) -> bool:
    """First standalone A-D letter in the output vs. the gold letter.

    A pilot-level spot check, not the real grader (no grader module
    exists yet in Phase 0 -- `exact_match_mc` in configs/datasets.yaml
    is scope documentation, see docs/decisions.md)."""
    match = re.search(r"\b([A-D])\b", generated_text.strip())
    return bool(match) and match.group(1) == gold_letter


def _run_one_item(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    layers_to_capture: set[int],
) -> dict[str, Any]:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    gen_start = time.perf_counter()
    with torch.no_grad():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_time_s = time.perf_counter() - gen_start

    full_ids = gen_out[0:1]
    total_len = full_ids.shape[1]
    generated_text = tokenizer.decode(full_ids[0, prompt_len:], skip_special_tokens=True)
    finish_reason = "eos" if full_ids[0, -1].item() == tokenizer.eos_token_id else "length"

    cap = AttentionCapture(layers_to_capture=layers_to_capture)
    cap.install(model)
    query_positions = _sample_positions(prompt_len, total_len)
    try:
        with torch.no_grad():
            model(full_ids)
    finally:
        cap.uninstall(model)

    tensors: dict[str, torch.Tensor] = {}
    oracle_rows = []
    for layer_idx, captures in cap.layer_captures.items():
        c = captures[0]
        tensors[f"k_layer{layer_idx}"] = c.key[0]  # (num_kv_heads, kv_len, head_dim)
        tensors[f"v_layer{layer_idx}"] = c.value[0]

        q_at_sampled = c.query[:, :, query_positions, :]
        tensors[f"q_layer{layer_idx}"] = q_at_sampled[0]  # (num_q_heads, num_sampled, head_dim)

        weights = causal_attention_weights(q_at_sampled, c.key, query_positions)
        counts = tokens_to_mass(weights, MASS_THRESHOLDS)
        ent = entropy(weights)
        lse = log_sum_exp_denominator(q_at_sampled, c.key, query_positions)
        sink = sink_mass(weights, num_sink=NUM_SINK)
        prompt_mass, gen_mass = prompt_vs_generated_mass(weights, prompt_len=prompt_len)
        local_mass_by_window = {
            w: local_window_mass(weights, query_positions, w) for w in LOCAL_WINDOWS
        }

        num_q_heads = weights.shape[1]
        for qi, pos in enumerate(query_positions.tolist()):
            for h in range(num_q_heads):
                row = {
                    "layer": layer_idx,
                    "head": h,
                    "position": pos,
                    "entropy": ent[0, h, qi].item(),
                    "log_sum_exp": lse[0, h, qi].item(),
                    "sink_mass": sink[0, h, qi].item(),
                    "prompt_mass": prompt_mass[0, h, qi].item(),
                    "gen_mass": gen_mass[0, h, qi].item(),
                }
                for p in MASS_THRESHOLDS:
                    row[f"tokens_to_{p}"] = counts[p][0, h, qi].item()
                for w in LOCAL_WINDOWS:
                    row[f"local_mass_w{w}"] = local_mass_by_window[w][0, h, qi].item()
                oracle_rows.append(row)

    for layer_idx, rcaptures in cap.residual_captures.items():
        rc = rcaptures[0]
        tensors[f"residual_layer{layer_idx}"] = rc.hidden_states[0, query_positions, :]

    return {
        "tensors": tensors,
        "oracle_rows": oracle_rows,
        "prompt_len": prompt_len,
        "total_len": total_len,
        "generated_text": generated_text,
        "finish_reason": finish_reason,
        "gen_time_s": gen_time_s,
        "query_positions": query_positions.tolist(),
    }


def run_pilot(
    data_root: Path,
    model_hf_id: str = "Qwen/Qwen3-1.7B",
    num_aime: int = 5,
    num_gpqa: int = 3,
    num_ruler: int = 5,
    num_phase_switch: int = 2,
    max_new_tokens: int = 512,
    ruler_target_tokens: int = 2048,
    phase_switch_target_tokens: int = 2048,
) -> dict[str, Any]:
    import pandas as pd

    from sparsesel.config import ModelConfig, SamplingConfig

    config = ModelConfig(
        role="pilot",
        hf_id=model_hf_id,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        sampling=SamplingConfig(temperature=0.6, top_p=0.95, max_new_tokens=max_new_tokens),
    )
    model, tokenizer = load_model_and_tokenizer(config)
    num_layers = model.config.num_hidden_layers
    layers_to_capture = {0, num_layers // 2, num_layers - 1}

    all_records: list[TraceRecord] = []
    oracle_dfs: list[pd.DataFrame] = []
    summary_rows = []

    aime_items = load_aime("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103")[:num_aime]
    for i, item in enumerate(aime_items):
        trace_id = f"aime_{i}"
        result = _run_one_item(model, tokenizer, item["prompt"], max_new_tokens, layers_to_capture)
        correct = _grade_aime(result["generated_text"], item["answer"])
        record = write_trace(
            data_root,
            model=model_hf_id,
            dataset="aime_pilot",
            trace_id=trace_id,
            tensors=result["tensors"],
            meta={
                "prompt_len": result["prompt_len"],
                "total_len": result["total_len"],
                "correct": correct,
                "finish_reason": result["finish_reason"],
                "generated_text": result["generated_text"][:2000],
                "gold_answer": item["answer"],
                "query_positions": result["query_positions"],
            },
        )
        all_records.append(record)
        df = pd.DataFrame(result["oracle_rows"])
        df["trace_id"] = trace_id
        df["dataset"] = "aime_pilot"
        oracle_dfs.append(df)
        summary_rows.append(
            {"dataset": "aime_pilot", "trace_id": trace_id, "correct": correct,
             "total_len": result["total_len"], "gen_time_s": result["gen_time_s"]}
        )  # fmt: skip
        print(f"  aime[{i}] correct={correct} len={result['total_len']}")

    gpqa_items = load_gpqa_diamond("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6")[
        :num_gpqa
    ]
    for i, item in enumerate(gpqa_items):
        trace_id = f"gpqa_{i}"
        result = _run_one_item(model, tokenizer, item["prompt"], max_new_tokens, layers_to_capture)
        correct = _grade_mc(result["generated_text"], item["answer"])
        record = write_trace(
            data_root,
            model=model_hf_id,
            dataset="gpqa_pilot",
            trace_id=trace_id,
            tensors=result["tensors"],
            meta={
                "prompt_len": result["prompt_len"],
                "total_len": result["total_len"],
                "correct": correct,
                "finish_reason": result["finish_reason"],
                "generated_text": result["generated_text"][:2000],
                "gold_answer": item["answer"],
                "query_positions": result["query_positions"],
            },
        )
        all_records.append(record)
        df = pd.DataFrame(result["oracle_rows"])
        df["trace_id"] = trace_id
        df["dataset"] = "gpqa_pilot"
        oracle_dfs.append(df)
        summary_rows.append(
            {"dataset": "gpqa_pilot", "trace_id": trace_id, "correct": correct,
             "total_len": result["total_len"], "gen_time_s": result["gen_time_s"]}
        )  # fmt: skip
        print(f"  gpqa[{i}] correct={correct} len={result['total_len']}")

    for i in range(num_ruler):
        task_name = list(GENERATORS.keys())[i % len(GENERATORS)]
        gen_fn = GENERATORS[task_name]
        item = gen_fn(tokenizer, ruler_target_tokens, i)
        trace_id = f"ruler_{task_name}_{i}"
        result = _run_one_item(model, tokenizer, item.prompt, max_new_tokens, layers_to_capture)
        correct = score_ruler_item(item, result["generated_text"])
        record = write_trace(
            data_root,
            model=model_hf_id,
            dataset="ruler_pilot",
            trace_id=trace_id,
            tensors=result["tensors"],
            meta={
                "prompt_len": result["prompt_len"],
                "total_len": result["total_len"],
                "correct": correct,
                "finish_reason": result["finish_reason"],
                "generated_text": result["generated_text"][:2000],
                "gold_answer": item.answer,
                "ruler_task": task_name,
                "query_positions": result["query_positions"],
            },
        )
        all_records.append(record)
        df = pd.DataFrame(result["oracle_rows"])
        df["trace_id"] = trace_id
        df["dataset"] = "ruler_pilot"
        oracle_dfs.append(df)
        summary_rows.append(
            {"dataset": "ruler_pilot", "trace_id": trace_id, "correct": correct,
             "total_len": result["total_len"], "gen_time_s": result["gen_time_s"]}
        )  # fmt: skip
        print(f"  ruler[{i}:{task_name}] correct={correct} len={result['total_len']}")

    for i in range(num_phase_switch):
        item = generate_phase_switch_item(tokenizer, phase_switch_target_tokens, seed=i)
        trace_id = f"phase_switch_{i}"
        result = _run_one_item(model, tokenizer, item.prompt, max_new_tokens, layers_to_capture)
        correct = item.final_answer.lower() in result["generated_text"].lower()
        record = write_trace(
            data_root,
            model=model_hf_id,
            dataset="phase_switch_pilot",
            trace_id=trace_id,
            tensors=result["tensors"],
            meta={
                "prompt_len": result["prompt_len"],
                "total_len": result["total_len"],
                "correct": correct,
                "finish_reason": result["finish_reason"],
                "generated_text": result["generated_text"][:2000],
                "gold_answer": item.final_answer,
                "fact_char_position": item.fact_char_position,
                "query_positions": result["query_positions"],
            },
        )
        all_records.append(record)
        df = pd.DataFrame(result["oracle_rows"])
        df["trace_id"] = trace_id
        df["dataset"] = "phase_switch_pilot"
        oracle_dfs.append(df)
        summary_rows.append(
            {"dataset": "phase_switch_pilot", "trace_id": trace_id, "correct": correct,
             "total_len": result["total_len"], "gen_time_s": result["gen_time_s"]}
        )  # fmt: skip
        print(f"  phase_switch[{i}] correct={correct} len={result['total_len']}")

    append_to_manifest(data_root, all_records)
    oracle_combined = pd.concat(oracle_dfs, ignore_index=True)
    oracle_path = data_root / "traces" / "pilot_oracle_stats.parquet"
    oracle_combined.to_parquet(oracle_path, index=False)

    return {
        "num_traces": len(all_records),
        "summary_rows": summary_rows,
        "oracle_stats_path": str(oracle_path),
    }
