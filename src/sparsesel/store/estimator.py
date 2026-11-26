"""Trace-bank storage estimator. Run before any full capture job (see §4.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def bytes_per_trace(
    num_layers_sampled: int,
    num_positions_full: int,
    num_kv_positions: int,
    num_kv_heads: int,
    num_q_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> dict[str, int]:
    """Estimate bytes for the full-tensor capture of one trace (§4.5).

    Stores k, v at all KV positions; q and residual-stream at sampled query
    positions only, for `num_layers_sampled` layers.
    """
    k_bytes = num_layers_sampled * num_kv_positions * num_kv_heads * head_dim * dtype_bytes
    v_bytes = k_bytes
    q_bytes = num_layers_sampled * num_positions_full * num_q_heads * head_dim * dtype_bytes
    hidden_dim = num_q_heads * head_dim
    resid_bytes = num_layers_sampled * num_positions_full * hidden_dim * dtype_bytes
    total = k_bytes + v_bytes + q_bytes + resid_bytes
    return {
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "q_bytes": q_bytes,
        "residual_bytes": resid_bytes,
        "total_bytes": total,
    }


def estimate_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Estimate total trace-bank storage from a capture.yaml-like config dict."""
    model = config["model"]
    datasets = config["datasets"]
    layers_sampled = config.get("layers_sampled", 8)
    dtype_bytes = 2

    rows = []
    grand_total = 0
    for ds in datasets:
        n_items = ds["num_items"]
        seq_len = ds["approx_tokens"]
        n_query_positions = max(1, seq_len // 8)  # every 8th decode position, roughly
        per_trace = bytes_per_trace(
            num_layers_sampled=layers_sampled,
            num_positions_full=n_query_positions,
            num_kv_positions=seq_len,
            num_kv_heads=model["num_kv_heads"],
            num_q_heads=model["num_q_heads"],
            head_dim=model["head_dim"],
            dtype_bytes=dtype_bytes,
        )
        ds_total = per_trace["total_bytes"] * n_items
        grand_total += ds_total
        rows.append(
            {
                "dataset": ds["name"],
                "num_items": n_items,
                "approx_tokens": seq_len,
                "per_trace_gib": per_trace["total_bytes"] / 1024**3,
                "dataset_total_gib": ds_total / 1024**3,
            }
        )
    return {"model": model["name"], "rows": rows, "grand_total_gib": grand_total / 1024**3}


def run_estimate_cli(config_path: Path) -> None:
    if not config_path.exists():
        print(f"Config not found: {config_path}. Create it from configs/capture.yaml.example.")
        raise SystemExit(1)
    config = yaml.safe_load(config_path.read_text())
    result = estimate_from_config(config)
    print(f"Model: {result['model']}")
    for row in result["rows"]:
        print(
            f"  {row['dataset']:30s} n={row['num_items']:4d} "
            f"~{row['approx_tokens']:>7d} tok  "
            f"{row['per_trace_gib']:.4f} GiB/trace -> {row['dataset_total_gib']:.2f} GiB"
        )
    print(f"Grand total: {result['grand_total_gib']:.2f} GiB")
