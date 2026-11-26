"""First-look analyses on the pilot trace bank (§4.8).

PRELIMINARY: run on the pilot trace bank (12 traces: 5 AIME, 5 RULER, 2
phase-switch, Qwen3-1.7B, short generations), not the full Qwen3-8B
trace bank. Sample sizes are stated on every figure. See
reports/phase0/REPORT.md for how these should and shouldn't be read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sparsesel.metrics.replay import evaluate_selector  # noqa: E402
from sparsesel.selectors.native import OracleTopK, Quest, RandomSelector, SinkLocal  # noqa: E402
from sparsesel.store.tracebank import load_manifest  # noqa: E402

FIGURE_DPI = 150


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def plot_trace_bank_summary(
    manifest: pd.DataFrame, out_dir: Path, tables_dir: Path
) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    datasets = sorted(manifest["dataset"].unique())
    accuracies = [manifest[manifest["dataset"] == d]["correct"].mean() for d in datasets]
    axes[0].bar(datasets, accuracies, color="#4C72B0")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1)
    axes[0].set_title(f"Accuracy per dataset (n={len(manifest)} traces)")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].hist(manifest["total_len"], bins=10, color="#55A868")
    axes[1].set_xlabel("total length (tokens)")
    axes[1].set_ylabel("count")
    axes[1].set_title("Output-length distribution (pilot)")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"trace_bank_summary.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)

    summary = {
        "n_traces": len(manifest),
        "accuracy_by_dataset": dict(zip(datasets, accuracies, strict=True)),
        "total_len_mean": float(manifest["total_len"].mean()),
        "total_len_min": int(manifest["total_len"].min()),
        "total_len_max": int(manifest["total_len"].max()),
    }
    (tables_dir / "trace_bank_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot_concentration_by_layer(
    oracle_stats: pd.DataFrame, out_dir: Path, tables_dir: Path
) -> dict[str, Any]:
    layers = sorted(oracle_stats["layer"].unique())
    data_90 = [oracle_stats[oracle_stats["layer"] == layer]["tokens_to_0.9"] for layer in layers]
    data_99 = [oracle_stats[oracle_stats["layer"] == layer]["tokens_to_0.99"] for layer in layers]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    axes[0].boxplot(data_90, tick_labels=[str(layer) for layer in layers])
    axes[0].set_title("Tokens to 90% mass, by layer")
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("tokens")
    axes[1].boxplot(data_99, tick_labels=[str(layer) for layer in layers])
    axes[1].set_title("Tokens to 99% mass, by layer")
    axes[1].set_xlabel("layer")
    fig.suptitle(f"Attention-mass concentration (n={len(oracle_stats)} (layer,head,pos) rows)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"concentration_by_layer.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)

    table = (
        oracle_stats.groupby("layer")[["tokens_to_0.9", "tokens_to_0.99"]]
        .median()
        .reset_index()
        .to_dict(orient="records")
    )
    (tables_dir / "concentration_by_layer.json").write_text(json.dumps(table, indent=2))
    return {"rows": table}


def plot_locality_vs_position(
    oracle_stats: pd.DataFrame, out_dir: Path, tables_dir: Path
) -> dict[str, Any]:
    df = oracle_stats.copy()
    df["outside_local_512"] = 1.0 - df["local_mass_w512"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for dataset, group in df.groupby("dataset"):
        decode_positions = group[group["position"] >= group["position"].min()]
        binned = decode_positions.groupby(
            pd.cut(decode_positions["position"], bins=10), observed=True
        )["outside_local_512"].mean()
        ax.plot(
            [interval.mid for interval in binned.index],  # type: ignore[attr-defined]
            binned.to_numpy(),
            marker="o",
            label=f"{dataset} (n={len(group)})",
        )
    ax.set_xlabel("position")
    ax.set_ylabel("mass outside 512-token local window")
    ax.set_title("Locality: mass outside local window vs. position")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"locality_vs_position.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)

    prompt_vs_gen = (
        df.groupby("dataset")[["prompt_mass", "gen_mass"]]
        .mean()
        .reset_index()
        .to_dict(orient="records")
    )
    (tables_dir / "locality_prompt_vs_gen.json").write_text(json.dumps(prompt_vs_gen, indent=2))
    return {"prompt_vs_gen": prompt_vs_gen}


def plot_selectors_vs_position(
    data_root: Path,
    manifest: pd.DataFrame,
    out_dir: Path,
    tables_dir: Path,
    budget_frac: float = 0.02,
) -> dict[str, Any]:
    selectors = {
        "oracle_topk": OracleTopK(),
        "sink_local": SinkLocal(num_sink=32, window=64),
        "quest": Quest(page_size=16),
        "random": RandomSelector(seed=0),
    }
    rows = []
    for _, trace_row in manifest.iterrows():
        tensors_path = data_root / trace_row["tensors_path"]
        if not tensors_path.exists():
            continue
        tensors = load_file(str(tensors_path))
        meta_path = data_root / trace_row["meta_path"]
        meta = json.loads(meta_path.read_text())
        query_positions_all = meta["query_positions"]

        layer_keys = [k for k in tensors if k.startswith("k_layer")]
        for k_key in layer_keys:
            layer_idx = k_key.replace("k_layer", "")
            k = tensors[k_key].unsqueeze(0)  # (1, num_kv_heads, kv_len, head_dim)
            v = tensors[f"v_layer{layer_idx}"].unsqueeze(0)
            q_full = tensors[f"q_layer{layer_idx}"].unsqueeze(0)  # (1, num_q_heads, n_sampled, hd)

            kv_len = k.shape[2]
            budget = max(1, int(kv_len * budget_frac))
            for qi, pos in enumerate(query_positions_all):
                if pos >= kv_len:
                    continue
                q_at_pos = q_full[:, :, qi : qi + 1, :]
                qp = torch.tensor([pos])
                for name, selector in selectors.items():
                    metrics = evaluate_selector(selector, q_at_pos, k, v, budget, qp)
                    rows.append(
                        {
                            "selector": name,
                            "position": pos,
                            "dataset": trace_row["dataset"],
                            "mass_recall": metrics.mass_recall.mean().item(),
                        }
                    )

    df = pd.DataFrame(rows)
    if df.empty:
        return {"rows": 0}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in df.groupby("selector"):
        binned = group.groupby(pd.cut(group["position"], bins=8), observed=True)["mass_recall"]
        means = binned.mean()
        x = [interval.mid for interval in means.index]  # type: ignore[attr-defined]
        ax.plot(x, means.to_numpy(), marker="o", label=f"{name} (n={len(group)})")
    ax.set_xlabel("position")
    ax.set_ylabel(f"attention-mass recall @ {budget_frac:.0%} budget")
    ax.set_title("Selectors vs. decode position (pilot)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"selectors_vs_position.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)

    summary = {}
    for name, group in df.groupby("selector"):
        lo, hi = _bootstrap_ci(group["mass_recall"].to_numpy())
        summary[name] = {
            "mean_mass_recall": float(group["mass_recall"].mean()),
            "ci95": [lo, hi],
            "n": len(group),
        }
    (tables_dir / "selectors_vs_position.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot_drift_teaser(
    data_root: Path, manifest: pd.DataFrame, out_dir: Path, tables_dir: Path
) -> dict[str, Any]:
    rows = []
    for _, trace_row in manifest.iterrows():
        tensors_path = data_root / trace_row["tensors_path"]
        if not tensors_path.exists():
            continue
        tensors = load_file(str(tensors_path))
        meta = json.loads((data_root / trace_row["meta_path"]).read_text())
        prompt_len = meta["prompt_len"]
        query_positions = meta["query_positions"]

        layer_keys = [k for k in tensors if k.startswith("q_layer")]
        for q_key in layer_keys:
            q = tensors[q_key].float()  # (num_q_heads, n_sampled, head_dim)
            positions = torch.tensor(query_positions)
            prompt_mask = positions < prompt_len
            decode_mask = ~prompt_mask
            if prompt_mask.sum() < 2 or decode_mask.sum() < 1:
                continue
            prompt_q = q[:, prompt_mask, :]
            decode_q = q[:, decode_mask, :]
            prompt_mean = prompt_q.mean(dim=1)  # (num_q_heads, head_dim)
            prompt_std = prompt_q.std(dim=1).mean().clamp_min(1e-6)
            decode_mean = decode_q.mean(dim=1)

            shift_norm = (decode_mean - prompt_mean).norm(dim=-1).mean().item()
            drift_units = shift_norm / prompt_std.item()

            centered = prompt_q - prompt_mean.unsqueeze(1)
            cov = torch.einsum("hnd,hne->de", centered, centered) / max(1, centered.shape[1] - 1)
            eigvals = torch.linalg.eigvalsh(cov).clamp_min(0)
            participation_ratio = (eigvals.sum() ** 2) / (eigvals**2).sum().clamp_min(1e-12)

            rows.append(
                {
                    "dataset": trace_row["dataset"],
                    "layer": q_key.replace("q_layer", ""),
                    "drift_units": drift_units,
                    "participation_ratio": participation_ratio.item(),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return {"rows": 0}

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for dataset, group in df.groupby("dataset"):
        ax.scatter(group["participation_ratio"], group["drift_units"], label=dataset, alpha=0.7)
    ax.set_xlabel("participation ratio (effective rank of prompt-query spread)")
    ax.set_ylabel("query-mean drift (units of prompt spread)")
    ax.set_title(f"Drift teaser (n={len(df)} (trace,layer) rows)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"drift_teaser.{ext}", dpi=FIGURE_DPI)
    plt.close(fig)

    summary = {
        "mean_drift_units": float(df["drift_units"].mean()),
        "mean_participation_ratio": float(df["participation_ratio"].mean()),
        "n_rows": len(df),
    }
    (tables_dir / "drift_teaser.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_first_look(data_root: Path, figures_dir: Path, tables_dir: Path) -> dict[str, Any]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(data_root)
    if manifest.empty:
        return {"error": "no traces in manifest; run the pilot first"}

    oracle_path = data_root / "traces" / "pilot_oracle_stats.parquet"
    oracle_stats = pd.read_parquet(oracle_path) if oracle_path.exists() else pd.DataFrame()

    results: dict[str, Any] = {}
    results["trace_bank_summary"] = plot_trace_bank_summary(manifest, figures_dir, tables_dir)
    if not oracle_stats.empty:
        results["concentration_by_layer"] = plot_concentration_by_layer(
            oracle_stats, figures_dir, tables_dir
        )
        results["locality_vs_position"] = plot_locality_vs_position(
            oracle_stats, figures_dir, tables_dir
        )
    results["selectors_vs_position"] = plot_selectors_vs_position(
        data_root, manifest, figures_dir, tables_dir
    )
    results["drift_teaser"] = plot_drift_teaser(data_root, manifest, figures_dir, tables_dir)
    return results
