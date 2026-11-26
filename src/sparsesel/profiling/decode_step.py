"""Decode-step breakdown for a real model (§4.7, item 2): time per step
for attention vs. MLP vs. the rest, and tokens/s, across contexts and
batch sizes. Marks configurations that do not fit in GPU memory."""

from __future__ import annotations

from typing import Any

import torch

from sparsesel.profiling.bench_utils import time_cuda


class _ModuleTimer:
    """Sums elapsed CUDA time for all submodules whose name contains
    `keyword`, across forward calls, via pre/post hooks with CUDA events.
    Adds instrumentation overhead; used only for the attn/mlp/other
    decomposition, not for the headline step-time number (which is timed
    separately, uninstrumented, by `time_cuda`)."""

    def __init__(self, model: torch.nn.Module, keyword: str) -> None:
        self.keyword = keyword
        self.total_ms = 0.0
        self._starts: dict[int, torch.cuda.Event] = {}
        self._handles = []
        for name, module in model.named_modules():
            if keyword in name.split(".")[-1]:
                h1 = module.register_forward_pre_hook(self._pre_hook(module))
                h2 = module.register_forward_hook(self._post_hook(module))
                self._handles.extend([h1, h2])

    def _pre_hook(self, module):
        def hook(mod, args):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self._starts[id(module)] = start

        return hook

    def _post_hook(self, module):
        def hook(mod, args, output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            torch.cuda.synchronize()
            start = self._starts.pop(id(module))
            self.total_ms += start.elapsed_time(end)

        return hook

    def reset(self) -> None:
        self.total_ms = 0.0

    def remove(self) -> None:
        for h in self._handles:
            h.remove()


def decode_step_breakdown(
    model,
    context_len: int,
    batch_size: int,
    device: str = "cuda",
) -> dict[str, Any]:
    """Build a KV cache of `context_len` tokens for `batch_size` sequences,
    then time one decode step (1 new token per sequence), with a rough
    attention-vs-MLP-vs-rest decomposition from per-submodule hooks."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    vocab_size = model.config.vocab_size
    prompt_ids = torch.randint(0, vocab_size, (batch_size, context_len), device=device)

    try:
        with torch.no_grad():
            prefill_out = model(prompt_ids, use_cache=True)
        past_key_values = prefill_out.past_key_values
        next_token = torch.randint(0, vocab_size, (batch_size, 1), device=device)

        def decode_op():
            with torch.no_grad():
                model(next_token, past_key_values=past_key_values, use_cache=True)

        timing = time_cuda(decode_op, warmup=3, reps=10)
        peak_mem_gb = torch.cuda.max_memory_allocated() / 1024**3
        tokens_per_sec = batch_size / (timing.median_ms / 1000)

        attn_timer = _ModuleTimer(model, "self_attn")
        mlp_timer = _ModuleTimer(model, "mlp")
        n_instrumented_reps = 10
        for _ in range(n_instrumented_reps):
            decode_op()
        attn_ms = attn_timer.total_ms / n_instrumented_reps
        mlp_ms = mlp_timer.total_ms / n_instrumented_reps
        attn_timer.remove()
        mlp_timer.remove()
        # instrumented total may exceed the clean median due to hook overhead;
        # report attn/mlp as a *fraction* of the clean median, not absolute ms.
        instrumented_total = attn_ms + mlp_ms
        other_ms = max(0.0, timing.median_ms - instrumented_total)

        return {
            "context_len": context_len,
            "batch_size": batch_size,
            "fits_in_gpu_memory": True,
            "median_step_ms": timing.median_ms,
            "q1_step_ms": timing.q1_ms,
            "q3_step_ms": timing.q3_ms,
            "tokens_per_sec": tokens_per_sec,
            "peak_memory_gb": peak_mem_gb,
            "attn_ms_instrumented": attn_ms,
            "mlp_ms_instrumented": mlp_ms,
            "other_ms_instrumented": other_ms,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {
            "context_len": context_len,
            "batch_size": batch_size,
            "fits_in_gpu_memory": False,
            "median_step_ms": None,
            "q1_step_ms": None,
            "q3_step_ms": None,
            "tokens_per_sec": None,
            "peak_memory_gb": None,
            "attn_ms_instrumented": None,
            "mlp_ms_instrumented": None,
            "other_ms_instrumented": None,
        }
