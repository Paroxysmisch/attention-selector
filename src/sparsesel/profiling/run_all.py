"""Runs all GH200 profiling items (§4.7) and writes results to
reports/phase0/tables/profiling_*.json, plus a run.json."""

from __future__ import annotations

import json

import torch

from sparsesel.paths import reports_root
from sparsesel.profiling import bandwidth, decode_attention, decode_step, selector_primitives
from sparsesel.runmeta import write_run_json


def run_bandwidth_suite() -> dict:
    results: dict = {"hbm_read": [], "h2d_copy": [], "scattered_gather_cpu_side": []}
    for size_mb in (64, 256, 1024):
        results["hbm_read"].append(bandwidth.hbm_read_bandwidth(size_mb))
    for size_mb in (16, 64, 256):
        results["h2d_copy"].append(bandwidth.h2d_copy_bandwidth(size_mb))
    for page_size in (1, 16, 64):
        for frac in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            results["scattered_gather_cpu_side"].append(
                bandwidth.scattered_kv_gather_cpu_side(
                    num_tokens=65536, page_size=page_size, frac_selected=frac
                )
            )
    return results


def run_decode_attention_suite() -> dict:
    results: dict = {"dense": [], "sparse_gpu_kv": [], "sparse_cpu_kv": []}
    for kv_len in (8192, 32768, 131072):
        results["dense"].append(decode_attention.dense_decode_attention(kv_len))
        for k_sel in (512, 1024, 2048, 4096):
            if k_sel >= kv_len:
                continue
            results["sparse_gpu_kv"].append(
                decode_attention.sparse_decode_attention_gpu_kv(kv_len, k_sel)
            )
            results["sparse_cpu_kv"].append(
                decode_attention.sparse_decode_attention_cpu_kv(kv_len, k_sel)
            )
    return results


def run_selector_primitives_suite() -> dict:
    results: dict = {"hamming_scan": [], "exact_qk": [], "topk": []}
    for num_tokens in (32768, 131072):
        for num_heads in (8, 32):
            results["hamming_scan"].append(
                selector_primitives.hamming_scan_popcount(num_tokens, num_heads)
            )
            results["exact_qk"].append(selector_primitives.exact_qk_scoring(num_tokens, num_heads))
    for num_tokens in (32768, 131072, 1048576):
        results["topk"].append(selector_primitives.topk_benchmark(num_tokens, num_heads=8))
    return results


def run_decode_step_suite(model_hf_id: str = "Qwen/Qwen3-8B") -> dict:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_hf_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = model.to("cuda")  # type: ignore[arg-type]
    model.eval()

    results = []
    for context_len in (8192, 16384, 32768, 65536, 131072):
        for batch_size in (1, 4, 16, 32):
            row = decode_step.decode_step_breakdown(model, context_len, batch_size)
            results.append(row)
            print(
                f"  context={context_len:>7d} batch={batch_size:>3d} "
                f"fits={row['fits_in_gpu_memory']} "
                f"step_ms={row['median_step_ms']}"
            )
    del model
    torch.cuda.empty_cache()
    return {"model": model_hf_id, "rows": results}


def main() -> None:
    out_dir = reports_root() / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running bandwidth microbenchmarks...")
    bw = run_bandwidth_suite()
    (out_dir / "profiling_bandwidth.json").write_text(json.dumps(bw, indent=2))

    print("Running selector-primitive microbenchmarks...")
    sp = run_selector_primitives_suite()
    (out_dir / "profiling_selector_primitives.json").write_text(json.dumps(sp, indent=2))

    print("Running dense-vs-sparse decode attention microbenchmarks...")
    da = run_decode_attention_suite()
    (out_dir / "profiling_decode_attention.json").write_text(json.dumps(da, indent=2))

    print("Running decode-step breakdown for Qwen3-8B (this downloads the model)...")
    try:
        ds = run_decode_step_suite()
        (out_dir / "profiling_decode_step.json").write_text(json.dumps(ds, indent=2))
    except Exception as e:  # noqa: BLE001
        print(f"decode-step suite FAILED: {e}")
        (out_dir / "profiling_decode_step.json").write_text(json.dumps({"error": str(e)}, indent=2))

    write_run_json(out_dir, config={"suite": "profiling"})
    print(f"Wrote profiling tables to {out_dir}")


if __name__ == "__main__":
    main()
