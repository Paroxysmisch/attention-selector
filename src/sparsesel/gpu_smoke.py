"""GPU smoke test: bf16 matmul + scaled_dot_product_attention call."""

from __future__ import annotations

import time


def run_smoke_test() -> None:
    import torch

    if not torch.cuda.is_available():
        print("CUDA not available; smoke test FAILED.")
        raise SystemExit(1)

    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)}")

    a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c = a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"bf16 matmul 4096x4096: {dt * 1000:.2f} ms, output norm={c.float().norm().item():.2f}")

    q = torch.randn(1, 8, 128, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 128, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 128, 64, device=device, dtype=torch.bfloat16)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"SDPA call ok, output shape={tuple(out.shape)}, dtype={out.dtype}")

    print("GPU smoke test PASSED.")
