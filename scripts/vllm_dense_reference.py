"""Test 1.2b's dense reference generation (§5.1.2b step 1): fast
vLLM generation of the "ground truth" accuracy/length distribution
that the HF oracle engine's sparse runs get compared against.

Run via scripts/run_with_vllm_env.sh (isolated vLLM venv, no
`sparsesel` installed -- this script is self-contained). Items come
from a JSON file (list of {problem_id, dataset, prompt, answer})
prepared in the main venv; writes one JSON record per
(problem_id, sample_index) with the raw completion text, output
length, and the seed used, so the main venv can score and analyze
them afterward.

Per-request seeds use the *same* deterministic (problem_id,
sample_index) -> seed function as `paired_sampling.py::seed_for`
(reimplemented here, standalone, since this venv can't import
sparsesel) -- not because vLLM's sampling is expected to produce
token-identical output to the HF oracle engine at the same seed (it
won't: different sampling implementations), but so the dense
reference is itself reproducible across reruns, and so seed index 0
specifically can be paired against the HF oracle engine's own seed-0
runs for the first-divergence statistics §5.1.2b asks for (comparing
*accuracy and length distributions* between engines, not exact
tokens -- see docs/decisions.md for why these can't match token-for-
token regardless of seed).

Usage:
  scripts/run_with_vllm_env.sh scripts/vllm_dense_reference.py \
      --items <items.json> --out <out_dir> --model Qwen/Qwen3-8B \
      --num-samples 8 --max-tokens 3072
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def seed_for(problem_id: str, sample_index: int) -> int:
    key = f"{problem_id}::{sample_index}".encode()
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "big")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    items = json.loads(Path(args.items).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    completed_path = out_dir / "completed.json"
    completed: set[str] = (
        set(json.loads(completed_path.read_text())) if completed_path.exists() else set()
    )

    conversations = []
    metas = []
    sampling_params_list = []
    for item in items:
        for sample_index in range(args.num_samples):
            key = f"{item['problem_id']}::{sample_index}"
            if key in completed:
                continue
            conversations.append([{"role": "user", "content": item["prompt"]}])
            metas.append(
                {
                    "problem_id": item["problem_id"],
                    "dataset": item["dataset"],
                    "sample_index": sample_index,
                    "answer": item.get("answer"),
                }
            )
            sampling_params_list.append(
                SamplingParams(
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    seed=seed_for(item["problem_id"], sample_index),
                )
            )

    if not conversations:
        print(json.dumps({"n_new": 0, "note": "nothing left to generate"}))
        return

    t0 = time.perf_counter()
    llm = LLM(model=args.model, dtype="bfloat16")
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    outputs = llm.chat(
        conversations,
        sampling_params_list,
        chat_template_kwargs={"enable_thinking": True},
    )
    gen_s = time.perf_counter() - t0

    for meta, out in zip(metas, outputs, strict=True):
        record = {
            **meta,
            "completion_text": out.outputs[0].text,
            "output_len": len(out.outputs[0].token_ids),
            "finish_reason": out.outputs[0].finish_reason,
        }
        rec_path = out_dir / f"{meta['problem_id']}__{meta['sample_index']}.json"
        rec_path.write_text(json.dumps(record, indent=2))
        completed.add(f"{meta['problem_id']}::{meta['sample_index']}")

    completed_path.write_text(json.dumps(sorted(completed)))
    print(
        json.dumps(
            {
                "n_new": len(conversations),
                "load_s": load_s,
                "gen_s": gen_s,
                "aggregate_tok_per_s": sum(len(o.outputs[0].token_ids) for o in outputs) / gen_s,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
