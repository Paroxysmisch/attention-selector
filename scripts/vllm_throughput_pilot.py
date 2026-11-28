"""Throughput pilot for test 1.2b (§5.1.2b / docs/PLAN_phase1.md §2 step
8): measure vLLM's real decode throughput on Qwen3-8B before committing
to the staged dense-vs-sparse bisection under its 12h hard cap, per the
brief's own throughput-gating fallback (>=250 tok/s: full sample counts;
150-250: 3 samples/problem; <150: 2 samples + drop stage 5).

Run via scripts/run_with_vllm_env.sh (needs the isolated vLLM venv --
see docs/decisions.md for why vLLM can't live in the main project venv).
Prompts come from a JSON file (list of strings) prepared in the main
venv, since this script's venv doesn't have `sparsesel` installed.

Usage:
  scripts/run_with_vllm_env.sh scripts/vllm_throughput_pilot.py \
      --prompts <prompts.json> --model Qwen/Qwen3-8B --max-tokens 3072
"""

from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    with open(args.prompts) as f:
        prompts = json.load(f)

    t0 = time.perf_counter()
    llm = LLM(model=args.model, dtype="bfloat16")
    load_s = time.perf_counter() - t0

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
    )

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling)
    gen_s = time.perf_counter() - t0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    per_item = [len(o.outputs[0].token_ids) for o in outputs]

    result = {
        "n_prompts": len(prompts),
        "load_s": load_s,
        "gen_s": gen_s,
        "total_output_tokens": total_tokens,
        "tokens_per_item": per_item,
        "aggregate_tok_per_s": total_tokens / gen_s,
        "wall_clock_tok_per_s_per_item_mean": sum(n / gen_s for n in per_item) / len(per_item),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
