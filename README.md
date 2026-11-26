# sparsesel

Phase 0 foundations for a decode-time sparse-attention selector research
project. See [`docs/PLAN.md`](docs/PLAN.md) for the plan,
[`docs/decisions.md`](docs/decisions.md) for dated decisions/deviations,
and [`reports/phase0/REPORT.md`](reports/phase0/REPORT.md) for the full
Phase 0 report.

## Setup

```bash
uv sync --all-groups
```

If `$HOME` has limited space, redirect caches before anything else (see
`docs/decisions.md`):

```bash
export UV_CACHE_DIR=/path/with/space/.cache/uv
export HF_HOME=/path/with/space/.cache/huggingface
export XDG_CACHE_HOME=/path/with/space/.cache
export SPARSESEL_DATA=/path/with/space/data   # default: ./data
```

`HF_TOKEN` must be set in the environment (never written to files) for
gated models/datasets (Llama-3.1-8B-Instruct, GPQA-Diamond).

## Commands

```bash
uv run sparsesel env              # hardware/software report -> docs/environment.md
uv run sparsesel smoke-test        # GPU bf16 matmul + SDPA sanity check
uv run sparsesel store estimate     # storage estimate from configs/capture.yaml
uv run sparsesel pilot               # pilot generation + capture + trace bank
uv run sparsesel sanity-check         # online oracle-top-k vs dense, 5 AIME
uv run sparsesel profile               # GH200 profiling suites
uv run sparsesel report build            # regenerate all figures/tables
```

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest -q
```

vLLM (used only for trace generation, not capture) lives in a separate
venv due to an incompatible `torch` pin — see `scripts/setup_vllm_venv.sh`
and `scripts/run_with_vllm_env.sh`.
