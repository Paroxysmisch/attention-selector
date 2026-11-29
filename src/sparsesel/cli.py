"""sparsesel CLI (typer). `uv run sparsesel --help` for subcommands."""

from __future__ import annotations

from pathlib import Path

import typer

from sparsesel.paths import REPO_ROOT

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command()
def env() -> None:
    """Write a hardware/software environment report to docs/environment.md."""
    from sparsesel.env import write_environment_doc

    out_path = write_environment_doc(REPO_ROOT)
    typer.echo(f"Wrote environment report to {out_path}")


@app.command("smoke-test")
def smoke_test() -> None:
    """GPU smoke test: bf16 matmul + SDPA attention call."""
    from sparsesel.gpu_smoke import run_smoke_test

    run_smoke_test()


DEFAULT_CAPTURE_CONFIG = Path("configs/capture.yaml")

store_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(store_app, name="store")


@store_app.command("estimate")
def store_estimate(
    config: Path = typer.Option(DEFAULT_CAPTURE_CONFIG, help="Path to capture config YAML"),
) -> None:
    """Estimate trace-bank storage before running a full capture job."""
    from sparsesel.store.estimator import run_estimate_cli

    run_estimate_cli(config)


report_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(report_app, name="report")


@report_app.command("build")
def report_build() -> None:
    """Regenerate every Phase 0 figure and table from stored results."""
    from sparsesel.analysis.build import build_all

    build_all()


@app.command("profile")
def profile_all() -> None:
    """Run all GH200 profiling microbenchmarks (§4.7) and write results
    to reports/phase0/tables/."""
    from sparsesel.profiling.run_all import main as run_all_main

    run_all_main()


@app.command("sanity-check")
def online_sanity_check_cmd() -> None:
    """Online sanity check (§4.6): oracle top-k @2% budget via simulated
    sparsity vs. dense, on 5 AIME problems with Qwen3-1.7B."""
    import json

    from sparsesel.generate.online_sanity_check import run_online_sanity_check
    from sparsesel.paths import reports_root

    result = run_online_sanity_check()
    out_path = reports_root() / "tables" / "online_sanity_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    typer.echo(json.dumps(result["summary"], indent=2))


@app.command("pilot")
def run_pilot_cmd() -> None:
    """Run the Phase 0 pilot: Qwen3-1.7B on a few AIME/GPQA/RULER/phase-
    switch items, end to end through generation, capture, and the trace
    bank."""
    import json

    from sparsesel.generate.pilot import run_pilot
    from sparsesel.paths import data_root

    result = run_pilot(data_root())
    typer.echo(json.dumps({k: v for k, v in result.items() if k != "summary_rows"}, indent=2))


p1_app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(p1_app, name="p1")


@p1_app.command("concentration")
def p1_concentration_cmd(
    config: Path = typer.Option(Path("configs/phase1/concentration.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/concentration")),
) -> None:
    """Test 1.1 (§5.1.1): concentration -- how sparse is attention, and
    how variable? Resumable: rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.concentration import run_concentration_job

    agg = run_concentration_job(config, run_dir)
    typer.echo(json.dumps({"n_traces": agg["n_traces"], "n_rows": agg["n_rows"]}, indent=2))


@p1_app.command("local-vs-retrieval")
def p1_local_vs_retrieval_cmd(
    concentration_run_dir: Path = typer.Option(Path("data/phase1_runs/concentration")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/local_vs_retrieval")),
) -> None:
    """Test 1.3 (§5.1.3): local vs. retrieval -- derived from test 1.1's
    already-stored raw rows, no new generation or forward pass."""
    import json

    from sparsesel.analysis.phase1.local_vs_retrieval import run_local_vs_retrieval_job

    agg = run_local_vs_retrieval_job(concentration_run_dir, run_dir)
    typer.echo(
        json.dumps(
            {
                "n_rows": agg["n_rows"],
                "local_only_fraction": agg["local_only_fraction"],
                "frac_retrieval_heads": agg["retrieval_heads"]["frac_retrieval_heads"],
            },
            indent=2,
        )
    )


@p1_app.command("oracle-sufficiency")
def p1_oracle_sufficiency_cmd(
    config: Path = typer.Option(Path("configs/phase1/oracle_sufficiency.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/oracle_sufficiency")),
) -> None:
    """Test 1.2a (§5.1.2a): oracle sufficiency budget sweep -- per-step
    KL(dense || sparse-at-budget-B) for a range of B, and whether
    top-p@0.99 matches top-k's KL at a lower average budget. Resumable:
    rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.oracle_sufficiency import run_oracle_sufficiency_job

    agg = run_oracle_sufficiency_job(config, run_dir)
    typer.echo(json.dumps(agg, indent=2))


@p1_app.command("drift")
def p1_drift_cmd(
    config: Path = typer.Option(Path("configs/phase1/concentration.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/drift")),
    layers: str = typer.Option("0,18,35", help="Comma-separated layer indices to capture"),
) -> None:
    """Test 1.6 (§5.1.6): drift anatomy -- runs its own teacher-forced
    forward (real query trajectories needed; the online pass only keeps
    scalars). Resumable: rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.drift_job import run_drift_job

    layer_set = {int(x) for x in layers.split(",")}
    agg = run_drift_job(config, run_dir, layers=layer_set)
    typer.echo(
        json.dumps(
            {
                "n_traces": agg["n_traces"],
                "grows_with_position": agg.get("grows_with_position"),
                "top4_explains_ge_70pct": agg.get("top4_explains_ge_70pct"),
            },
            indent=2,
        )
    )


@p1_app.command("layer-sensitivity")
def p1_layer_sensitivity_cmd(
    config: Path = typer.Option(Path("configs/phase1/layer_sensitivity.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/layer_sensitivity")),
) -> None:
    """Test 1.8 (§5.1.8): layer sensitivity -- per-layer ablation KL
    (sparsify only layer L) plus a single gradient-norm backward pass
    per trace, to see where sensitivity peaks across layers. Resumable:
    rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.layer_sensitivity import run_layer_sensitivity_job

    agg = run_layer_sensitivity_job(config, run_dir)
    typer.echo(
        json.dumps(
            {
                "n_traces": agg.get("n_traces"),
                "argmax_layer": agg.get("argmax_layer"),
                "mean_by_region": agg.get("mean_by_region"),
            },
            indent=2,
        )
    )


@p1_app.command("cross-layer-overlap")
def p1_cross_layer_overlap_cmd(
    config: Path = typer.Option(Path("configs/phase1/cross_layer_overlap.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/cross_layer_overlap")),
) -> None:
    """Test 1.5 (§5.1.5): cross-layer/head overlap -- can one layer's
    selection serve another layer? Resumable: rerunning skips
    already-completed traces."""
    import json

    from sparsesel.analysis.phase1.cross_layer_overlap import run_cross_layer_overlap_job

    agg = run_cross_layer_overlap_job(config, run_dir)
    typer.echo(
        json.dumps(
            {
                "n_traces": agg.get("n_traces"),
                "mutual_recall_block_radius": agg.get("mutual_recall_block_radius"),
                "mean_recall_to_other_layers": agg.get("mean_recall_to_other_layers"),
            },
            indent=2,
        )
    )


@p1_app.command("error-compounding")
def p1_error_compounding_cmd(
    config: Path = typer.Option(Path("configs/phase1/error_compounding.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/error_compounding")),
) -> None:
    """Test 1.9 (§5.1.9): error compounding -- single-step vs
    accumulated teacher-forced KL, decision-point permutation test,
    and (if test 1.2b's outputs are present) divergence-vs-outcomes.
    Resumable: rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.error_compounding import run_error_compounding_job

    agg = run_error_compounding_job(config, run_dir)
    typer.echo(json.dumps(agg, indent=2))


@p1_app.command("free-running")
def p1_free_running_cmd(
    config: Path = typer.Option(Path("configs/phase1/free_running.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/free_running")),
    hard_cap_hours: float = typer.Option(12.0),
) -> None:
    """Test 1.2b (§5.1.2b): free-running confirmation -- sweeps the
    configured sparse budgets through the HF oracle engine, scored
    against each problem's known answer. Resumable; stops starting new
    generation waves once `hard_cap_hours` has elapsed. The dense vLLM
    reference and its scoring are run separately (see
    scripts/vllm_dense_reference.py and
    sparsesel.analysis.phase1.free_running.load_vllm_completions)."""
    import json

    from sparsesel.analysis.phase1.free_running import run_free_running_job

    results = run_free_running_job(config, run_dir, hard_cap_hours=hard_cap_hours)
    typer.echo(json.dumps(results, indent=2))


@p1_app.command("phase-switch-dynamics")
def p1_phase_switch_dynamics_cmd(
    config: Path = typer.Option(Path("configs/phase1/phase_switch_dynamics.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/phase_switch_dynamics")),
) -> None:
    """Test 1.7 (§5.1.7): phase-switch dynamics -- event-aligned
    averages around boundaries, needle visibility, detectability
    probes. Resumable: rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.phase_switch_dynamics import run_phase_switch_dynamics_job

    agg = run_phase_switch_dynamics_job(config, run_dir)
    typer.echo(
        json.dumps(
            {
                "n_traces": agg.get("n_traces"),
                "boundary_kinds": agg.get("boundary_kinds"),
                "detectability_probes": agg.get("detectability_probes"),
            },
            indent=2,
        )
    )


@p1_app.command("temporal-stability")
def p1_temporal_stability_cmd(
    config: Path = typer.Option(Path("configs/phase1/temporal_stability.yaml")),
    run_dir: Path = typer.Option(Path("data/phase1_runs/temporal_stability")),
) -> None:
    """Test 1.4 (§5.1.4): temporal stability -- reuse recall R(Δ) of
    the oracle top-k set across decode steps, change-point detection.
    Resumable: rerunning skips already-completed traces."""
    import json

    from sparsesel.analysis.phase1.temporal_stability import run_temporal_stability_job

    agg = run_temporal_stability_job(config, run_dir)
    typer.echo(
        json.dumps(
            {
                "n_traces": agg.get("n_traces"),
                "reuse_horizon_delta_star": agg.get("reuse_horizon_delta_star"),
                "change_points": agg.get("change_points"),
            },
            indent=2,
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
