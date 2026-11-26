"""Shared CUDA-event timing helper for all profiling microbenchmarks (§4.7).

Uses CUDA events, warm-up iterations, and >=20 repetitions; reports
median and interquartile range, as required by the brief.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class TimingResult:
    median_ms: float
    q1_ms: float
    q3_ms: float
    samples_ms: list[float]


def time_cuda(fn: Callable[[], object], warmup: int = 5, reps: int = 20) -> TimingResult:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))

    samples_t = torch.tensor(samples)
    q1, median, q3 = torch.quantile(samples_t, torch.tensor([0.25, 0.5, 0.75])).tolist()
    return TimingResult(median_ms=median, q1_ms=q1, q3_ms=q3, samples_ms=samples)
