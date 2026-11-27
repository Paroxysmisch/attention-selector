"""Test 1.3 -- local vs. retrieval: how often is retrieval needed, and
what does it retrieve?

Operates on the same long-format (layer, head, position, ...) rows the
online analysis pass (§4.3) produces -- reuses `local_window_mass` and
`sink_mass`-derived quantities already computed there, plus a few extra
columns this module adds in `extra_local_stats` for the specific windows
W in {128, 512, 1024, 2048} the brief asks for (Phase 0/§4.3's defaults
only cover {128, 512, 1024}).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from sparsesel.capture.oracle_stats import causal_attention_weights, local_window_mass, sink_mass

DEFAULT_WINDOWS = (128, 512, 1024, 2048)


def extra_local_stats(
    query: torch.Tensor,
    key: torch.Tensor,
    query_positions: torch.Tensor,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    num_sink: int = 128,
) -> pd.DataFrame:
    """Per-(head, position) local-mass-at-window-W and sink+local-at-W
    (= sink_mass + local_window_mass, assuming the windows don't overlap
    with the sink region for W < kv_len - num_sink, which holds for the
    positions this is normally run at)."""
    weights = causal_attention_weights(query, key, query_positions)
    sink = sink_mass(weights, num_sink=num_sink)
    rows: list[dict[str, Any]] = []
    num_heads = weights.shape[1]
    local_by_w = {w: local_window_mass(weights, query_positions, w) for w in windows}
    for qi, pos in enumerate(query_positions.tolist()):
        for h in range(num_heads):
            row: dict[str, Any] = {"head": h, "position": int(pos)}
            for w in windows:
                local_mass_w = local_by_w[w][0, h, qi].item()
                row[f"nonlocal_mass_w{w}"] = 1.0 - min(1.0, sink[0, h, qi].item() + local_mass_w)
            rows.append(row)
    return pd.DataFrame(rows)


def derive_nonlocal_mass_from_online_pass(
    df: pd.DataFrame, windows: tuple[int, ...]
) -> pd.DataFrame:
    """Derive nonlocal_mass_w{W} columns directly from the online pass's
    (§4.3) existing `sink_mass` + `local_mass_w{W}` columns, for any W the
    online pass was already run with -- avoids a second generation +
    forward pass over the same corpus purely to get 1.3's windows when
    they overlap with what 1.1 already computed."""
    df = df.copy()
    for w in windows:
        col = f"local_mass_w{w}"
        if col not in df.columns:
            raise KeyError(
                f"{col} not in dataframe -- the online pass wasn't run with window {w}; "
                "rerun it with that window included in OnlinePassConfig.local_windows."
            )
        df[f"nonlocal_mass_w{w}"] = (1.0 - df["sink_mass"] - df[col]).clip(lower=0.0)
    return df


def local_only_fraction(df: pd.DataFrame, window: int = 512, threshold: float = 0.99) -> float:
    """Fraction of (step, head) pairs that are local-only: sink+local
    (at the given window) already reaches `threshold` of the mass."""
    col = f"nonlocal_mass_w{window}"
    return float((df[col] <= (1.0 - threshold)).mean())


def retrieval_heads(df: pd.DataFrame, window: int = 512) -> pd.DataFrame:
    """Per-(layer, head) mean non-local mass at the given window -- a
    ranked retrieval score, highest first."""
    col = f"nonlocal_mass_w{window}"
    group_cols = [c for c in ("layer", "head") if c in df.columns]
    out = df.groupby(group_cols)[col].mean().reset_index()
    out = out.rename(columns={col: "retrieval_score"})
    return out.sort_values("retrieval_score", ascending=False).reset_index(drop=True)


def prompt_vs_generated_nonlocal_split(df: pd.DataFrame, window: int = 512) -> dict[str, float]:
    """Among (step, head) pairs with non-trivial non-local mass at
    `window`, what fraction of *that* mass (approximated by
    `gen_mass`/`prompt_mass` already in the online-pass columns, when
    present) lands on generated vs. prompt tokens."""
    if "gen_mass" not in df.columns or "prompt_mass" not in df.columns:
        return {}
    nonlocal_mask = (
        df[f"nonlocal_mass_w{window}"] > 1e-6
        if f"nonlocal_mass_w{window}" in df.columns
        else df.index >= 0
    )
    subset = df[nonlocal_mask]
    if len(subset) == 0:
        return {"n_rows": 0, "gen_frac": float("nan"), "prompt_frac": float("nan")}
    total = (subset["gen_mass"] + subset["prompt_mass"]).clip(lower=1e-12)
    gen_frac = float((subset["gen_mass"] / total).mean())
    return {"n_rows": int(len(subset)), "gen_frac": gen_frac, "prompt_frac": 1.0 - gen_frac}


# P1.3's three headline numbers: local_only_fraction >= 0.4 at window=512/
# threshold=0.99, retrieval heads a minority (<15%) concentrated outside
# the first few layers, and (where decode position reaches far enough)
# gen_frac > 0.5 after ~8K decode steps. The brief does not give an exact
# cutoff for "retrieval head" -- RETRIEVAL_HEAD_CUTOFF below is this
# module's own operational choice, flagged as such wherever it is used.
RETRIEVAL_HEAD_CUTOFF = 0.1
FEW_LAYERS_CUTOFF = 4


def aggregate_local_vs_retrieval(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (128, 512, 1024),
    local_only_window: int = 512,
    local_only_threshold: float = 0.99,
    retrieval_window: int = 512,
    retrieval_head_cutoff: float = RETRIEVAL_HEAD_CUTOFF,
    few_layers_cutoff: int = FEW_LAYERS_CUTOFF,
) -> dict[str, Any]:
    """§5.1.3 outputs, derived from an online-pass dataframe (test 1.1's
    raw rows) with no extra generation or forward pass: local-only
    fraction, the ranked retrieval-head table plus a binary
    classification against `retrieval_head_cutoff`, and the
    prompt-vs-generated split of non-local mass by decode-position bin
    (so the brief's "after ~8K decode steps" claim can be checked against
    whatever decode range the corpus actually reaches)."""
    from sparsesel.analysis.phase1.concentration import position_bin

    df = derive_nonlocal_mass_from_online_pass(df, windows=windows)

    local_only = local_only_fraction(df, window=local_only_window, threshold=local_only_threshold)

    ranked = retrieval_heads(df, window=retrieval_window)
    ranked["is_retrieval_head"] = ranked["retrieval_score"] > retrieval_head_cutoff
    n_heads = len(ranked)
    n_retrieval = int(ranked["is_retrieval_head"].sum())
    retrieval_in_first_layers = ranked[
        ranked["is_retrieval_head"] & (ranked["layer"] < few_layers_cutoff)
    ]

    df = df.copy()
    decode_position: pd.Series = (df["position"] - df["prompt_len"]).clip(lower=0)  # type: ignore[assignment]
    df["decode_position"] = decode_position
    df["bin"] = position_bin(decode_position)
    by_bin: list[dict[str, Any]] = []
    for label, group in df.groupby("bin", observed=True):
        split = prompt_vs_generated_nonlocal_split(group, window=retrieval_window)
        if split:
            by_bin.append({"bin": str(label), **split})

    return {
        "n_rows": int(len(df)),
        "local_only_fraction": {
            "window": local_only_window,
            "threshold": local_only_threshold,
            "value": local_only,
        },
        "retrieval_heads": {
            "retrieval_window": retrieval_window,
            "cutoff": retrieval_head_cutoff,
            "note": "cutoff is this module's own choice, not specified by the brief",
            "n_heads": n_heads,
            "n_retrieval_heads": n_retrieval,
            "frac_retrieval_heads": n_retrieval / n_heads if n_heads else float("nan"),
            "n_retrieval_heads_in_first_layers": int(len(retrieval_in_first_layers)),
            "few_layers_cutoff": few_layers_cutoff,
            "ranked": ranked.to_dict(orient="records"),
        },
        "prompt_vs_generated_nonlocal_by_decode_bin": by_bin,
        "max_decode_position_seen": int(df["decode_position"].max()) if len(df) else 0,
    }


def run_local_vs_retrieval_job(concentration_run_dir: Path, run_dir: Path) -> dict[str, Any]:
    """Reads test 1.1's raw per-trace parquet files (already on disk from
    `run_concentration_job`) and writes test 1.3's aggregate -- no model
    load, no generation, no forward pass."""
    from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json

    raw_dir = concentration_run_dir / "raw"
    timer = RunTimer()
    with timer.stage("load_and_aggregate"):
        all_dfs = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))]
        full = pd.concat(all_dfs, ignore_index=True)
        agg = aggregate_local_vs_retrieval(full)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))
    write_run_json(run_dir, {"source_concentration_run_dir": str(concentration_run_dir)}, timer)
    return agg
