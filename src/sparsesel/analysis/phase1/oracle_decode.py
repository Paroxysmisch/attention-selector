"""Batched, paired-seeded decode loop for test 1.2b's free-running
confirmation (§5.1.2b).

`model.generate()` doesn't support external per-sequence RNG, so this
is a manual incremental-decode loop using the model's own KV cache
(`past_key_values`, `use_cache=True`): one forward per step, batched
across sequences, sampling via `paired_sampling.py`'s Gumbel-max step
so that two configurations sharing a seed emit identical tokens until
their logits differ enough to flip the argmax (§4.2).

No continuous refill (see `docs/decisions.md`): every sequence in a
batch runs until either it hits EOS or the whole batch hits
`max_new_tokens`, whichever is later for that batch -- finished
sequences keep "generating" (wasted compute, not wasted correctness:
their output is truncated at their own EOS position before being
returned) rather than being spliced out mid-batch. This is a
deliberate, documented tradeoff against implementing a general
continuous-batching scheduler from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine
from sparsesel.analysis.phase1.paired_sampling import (
    PairedSamplingConfig,
    gumbel_sample_step,
    make_generator,
)


@dataclass
class GeneratedSample:
    problem_id: str
    sample_index: int
    prompt_len: int
    output_ids: list[int]  # generated tokens only, truncated at EOS (EOS itself excluded)
    hit_eos: bool


def render_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    rendered: str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )  # type: ignore[assignment]
    return rendered


@torch.no_grad()
def batched_oracle_generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    problem_ids: list[str],
    sample_index: int,
    max_new_tokens: int,
    oracle_config: OracleMaskConfig | None,
    sampling_config: PairedSamplingConfig | None = None,
) -> list[GeneratedSample]:
    """One batch, one sample_index (seeds derived from
    (problem_id, sample_index) per sequence). `oracle_config=None` runs
    fully dense (no engine installed) -- used for the B=∞ equivalence
    check and the vLLM-dense-equivalent control."""
    sampling_config = sampling_config or PairedSamplingConfig()
    rendered = [render_prompt(tokenizer, p) for p in prompts]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids: Tensor = enc["input_ids"].to(model.device)  # type: ignore[attr-defined]
    attention_mask: Tensor = enc["attention_mask"].to(model.device)  # type: ignore[attr-defined]
    batch, prompt_len = input_ids.shape

    generators = [make_generator(pid, sample_index, device="cpu") for pid in problem_ids]

    # Left-pad-aware oracle masking (see oracle_mask.py / docs/decisions.md):
    # sink_offsets is fixed at each sequence's own leading-pad count;
    # key_valid starts as the prompt's padding mask and must be extended
    # by one (always-real) column every decode step, since every newly
    # generated token is real and kv_len grows -- done in-place on
    # engine.config below rather than re-installing the engine each step.
    left_pad_counts = (attention_mask == 0).sum(dim=1)
    engine: OracleMaskEngine | None = None
    if oracle_config is not None:
        padded_config = replace(
            oracle_config, key_valid=attention_mask.bool().clone(), sink_offsets=left_pad_counts
        )
        engine = OracleMaskEngine(padded_config)
        engine.install(model)

    eos_id: int = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0  # type: ignore[arg-type]
    finished = torch.zeros(batch, dtype=torch.bool, device=model.device)
    generated: list[list[int]] = [[] for _ in range(batch)]
    hit_eos = [False] * batch

    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        past = out.past_key_values
        next_logits = out.logits[:, -1, :]

        for _step in range(max_new_tokens):
            next_token = gumbel_sample_step(next_logits, generators, sampling_config)
            next_token = torch.where(finished, torch.full_like(next_token, eos_id), next_token)
            for i in range(batch):
                if not finished[i]:
                    tid = int(next_token[i].item())
                    if tid == eos_id:
                        finished[i] = True
                        hit_eos[i] = True
                    else:
                        generated[i].append(tid)
            if bool(finished.all().item()):
                break

            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(batch, 1, dtype=attention_mask.dtype, device=model.device),
                ],
                dim=1,
            )
            if engine is not None:
                engine.config.key_valid = attention_mask.bool()
            out = model(
                input_ids=next_token.unsqueeze(-1),
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_logits = out.logits[:, -1, :]
    finally:
        if engine is not None:
            engine.uninstall(model)

    return [
        GeneratedSample(
            problem_id=problem_ids[i],
            sample_index=sample_index,
            prompt_len=prompt_len,
            output_ids=generated[i],
            hit_eos=hit_eos[i],
        )
        for i in range(batch)
    ]


def decode_sample(tokenizer: PreTrainedTokenizerBase, sample: GeneratedSample) -> str:
    return tokenizer.decode(sample.output_ids)
