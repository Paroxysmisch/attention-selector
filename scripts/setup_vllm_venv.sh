#!/usr/bin/env bash
# One-time setup for the isolated vLLM venv used for trace generation (§4.4).
# vLLM pulls a torch version incompatible with the main project's pinned
# torch==2.10.0+cu128 (see docs/decisions.md), so it cannot live in the
# main uv project; it gets its own venv instead.
set -euo pipefail

VLLM_VENV_DIR="${VLLM_VENV_DIR:-/local/scratch/ys562/vllm_venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/local/scratch/ys562/.cache/uv}"

mkdir -p "$VLLM_VENV_DIR"
uv venv --python 3.12 "$VLLM_VENV_DIR/.venv"
uv pip install --python "$VLLM_VENV_DIR/.venv" vllm

echo "vLLM venv ready at $VLLM_VENV_DIR/.venv"
echo "Use scripts/run_with_vllm_env.sh to invoke it."
