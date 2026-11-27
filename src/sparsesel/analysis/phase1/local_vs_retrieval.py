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
