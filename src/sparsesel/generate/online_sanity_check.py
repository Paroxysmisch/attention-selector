"""Online sanity check (§4.6): run Qwen3-1.7B end to end with oracle
top-k at a 2% budget, implemented as simulated sparsity (a mask over the
dense computation, applied at every layer during real generation), on a
handful of AIME problems. Reports accuracy and output length against
dense, as a smoke test of the online path (not an offline replay).

Scaled down to short completions for session tractability -- see
docs/decisions.md -- so accuracy numbers here are not representative of
full AIME performance; the point is that the online sparse path runs
and produces *some* coherent output, not a quality benchmark.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from math_verify import parse, verify
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.data.loaders import load_aime
from sparsesel.gqa import expand_kv_heads
from sparsesel.models.loader import load_model_and_tokenizer

ONLINE_TOPK_ATTN_NAME = "sparsesel_online_oracle_topk"


def _make_oracle_topk_attention_fn(budget_frac: float):
    def attention_fn(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        kv_len = key.shape[2]
        q_len = query.shape[2]
        budget = max(1, int(kv_len * budget_frac))

        if q_len == 1 and budget < kv_len:
            # decode step: mask dense attention down to the true oracle top-k
            num_q_heads = query.shape[1]
            k_exp = expand_kv_heads(key, num_q_heads).float()
            scale = scaling if scaling is not None else 1.0 / (query.shape[-1] ** 0.5)
            scores = torch.einsum("bhqd,bhkd->bhqk", query.float(), k_exp) * scale
            _, topk_idx = torch.topk(scores, k=budget, dim=-1)

            mask = torch.full_like(scores, float("-inf"))
            mask.scatter_(-1, topk_idx, 0.0)
            mask = mask.to(query.dtype)
            combined_mask = mask if attention_mask is None else attention_mask + mask
            return sdpa_attention_forward(
                module,
                query,
                key,
                value,
                combined_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=False,
                **kwargs,
            )
        # prefill (or budget >= kv_len): dense, unmodified
        return sdpa_attention_forward(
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

    return attention_fn


def _grade(generated_text: str, gold_answer: str) -> bool:
    try:
        return bool(verify(parse(gold_answer), parse(generated_text)))
    except Exception:  # noqa: BLE001
        return False


def run_online_sanity_check(
    model_hf_id: str = "Qwen/Qwen3-1.7B",
    num_items: int = 5,
    max_new_tokens: int = 512,
    budget_frac: float = 0.02,
) -> dict[str, Any]:
    from sparsesel.config import ModelConfig, SamplingConfig

    config = ModelConfig(
        role="sanity_check",
        hf_id=model_hf_id,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        sampling=SamplingConfig(temperature=0.6, top_p=0.95, max_new_tokens=max_new_tokens),
    )
    model, tokenizer = load_model_and_tokenizer(config)

    items = load_aime("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103")[:num_items]

    results = {"dense": [], "sparse": []}
    for mode in ("dense", "sparse"):
        if mode == "sparse":
            AttentionInterface.register(
                ONLINE_TOPK_ATTN_NAME, _make_oracle_topk_attention_fn(budget_frac)
            )
            model.config._attn_implementation = ONLINE_TOPK_ATTN_NAME  # type: ignore[attr-defined]
        else:
            model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

        for item in items:
            inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)
            prompt_len = inputs["input_ids"].shape[1]  # type: ignore[attr-defined]
            start = time.perf_counter()
            with torch.no_grad():
                out: torch.Tensor = model.generate(  # type: ignore[assignment]
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
            elapsed = time.perf_counter() - start
            gen_text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
            correct = _grade(gen_text, item["answer"])
            results[mode].append(
                {
                    "correct": correct,
                    "output_len": out.shape[1] - prompt_len,
                    "elapsed_s": elapsed,
                }
            )

    model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]

    summary = {}
    for mode in ("dense", "sparse"):
        rows = results[mode]
        summary[mode] = {
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "mean_output_len": sum(r["output_len"] for r in rows) / len(rows),
            "mean_elapsed_s": sum(r["elapsed_s"] for r in rows) / len(rows),
        }
    return {"budget_frac": budget_frac, "num_items": num_items, "summary": summary, "raw": results}
